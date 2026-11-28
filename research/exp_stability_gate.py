"""Isolate uncertainty-based weighting while retaining the original validated learner."""
import numpy as np
import pandas as pd
from research.exp_receipt_dictionary import CACHE, ROOT, WORK
from research.rerank import compare
from research.exp_prediction_stability import bootstrap_draws
from research.paired_validation import compare_predictions


def run():
    cohort = pd.read_parquet(CACHE/'cohorts.parquet')
    rows = []
    for m in (2,3,4):
        fit = cohort.index[cohort.scoring_date.dt.month<m]
        ids = cohort.index[cohort.scoring_date.dt.month==m]
        quarters = pd.read_parquet(ROOT/f'research/oof/scores_{m}.parquet').quarters.loc[ids]
        table = pd.read_parquet(ROOT/f'research/oof/tail_predictions_{m}.parquet').loc[ids]
        draws = bootstrap_draws(cohort, m, fit, ids, table)
        mean = np.mean(draws,axis=0)
        noise = np.std(draws,axis=0)/(mean*(1-mean)+.02)
        rank = pd.Series(noise,index=ids).rank(pct=True)
        n = pd.read_parquet(CACHE/f'features_{m}.parquet',columns=['n_orders']).n_orders
        for key,weight in [('centered',.5+.4*(.5-rank)),('conservative',.65-.4*rank)]:
            candidate = quarters+weight*(table.lightgbm_plain-quarters)
            if m<4:
                low, high = compare_predictions(cohort.target.loc[ids],table.lightgbm_plain_half,candidate,repetitions=500)
                rows.append(dict(month=m,variant=key,delta_p025=low,delta_p975=high,**compare(cohort.target.loc[ids].astype(int),candidate,table.lightgbm_plain_half,n)))
            elif key==best['variant']:
                sample = pd.read_csv(ROOT/'sample_submission.csv')[['customer_id']]
                sample['score'] = sample.customer_id.map(candidate)
                test = pd.read_csv(ROOT/'test.csv')
                assert sample.customer_id.is_unique and set(sample.customer_id)==set(test.customer_id)
                assert sample.score.between(0,1).all() and len(sample)==len(test)
                dest = ROOT/'research/results/stability_gate_kaggle.csv'
                sample.to_csv(dest,index=False)
                sample.to_csv(dest.with_suffix('.zip'),index=False,compression=dict(method='zip',archive_name=dest.name))
        if m<4:
            pd.DataFrame(rows).to_csv(ROOT/'research/results/stability_gate.csv',index=False)
        if m==2:
            best=max(rows,key=lambda r:r['ap20'])
        if m==3:
            check=next(r for r in rows if r['month']==3 and r['variant']==best['variant'])
            print(best,check,flush=True)
            if best['ap20']<=.7785233428848994 or check['ap20']<=.785118034003418:
                break


if __name__=='__main__':
    WORK.mkdir(exist_ok=True,parents=True)
    run()
