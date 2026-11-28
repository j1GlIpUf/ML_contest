"""Estimate sensitivity of the final LightGBM to seed and customer reweighting."""
import numpy as np
import pandas as pd
from research.exp_receipt_dictionary import CACHE, ROOT, WORK
from research.rerank import compare
from research.tail_models import booster


def bootstrap_draws(clients, m, fit, ids, table):
    WORK.mkdir(exist_ok=True, parents=True)
    cols = pd.read_csv(ROOT/f'research/results/tail_selected_{m}.csv').feature.tolist()
    x = pd.concat([pd.read_parquet(CACHE/f'features_{i}.parquet',columns=cols) for i in range(1,m+1)])
    draws = [table.lightgbm_plain.to_numpy()]
    for seed in [7,13,37,53,89,103]:
        dst = WORK/f'stability_{m}_{seed}.parquet'
        if dst.exists():
            draws.append(pd.read_parquet(dst).score.loc[ids].to_numpy())
            continue
        rng = np.random.default_rng(seed)
        weights = .5+.5*rng.exponential(size=len(fit))
        model = booster('lightgbm').set_params(random_state=seed)
        model.fit(x.loc[fit],clients.target.loc[fit].astype(int),sample_weight=weights)
        p = pd.Series(model.predict_proba(x.loc[ids])[:,1],index=ids,name='score')
        p.to_frame().to_parquet(dst)
        draws.append(p.to_numpy())
    return np.stack(draws)


def run():
    clients = pd.read_parquet(CACHE/'cohorts.parquet')
    month = clients.scoring_date.dt.month
    results = []
    WORK.mkdir(parents=True,exist_ok=True)
    for m in (2,3,4):
        fit = clients.index[month<m]
        ids = clients.index[month==m]
        quarters = pd.read_parquet(ROOT/f'research/oof/scores_{m}.parquet').quarters.loc[ids]
        table = pd.read_parquet(ROOT/f'research/oof/tail_predictions_{m}.parquet').loc[ids]
        baseline = table.lightgbm_plain_half
        draws = bootstrap_draws(clients, m, fit, ids, table)
        mean = np.mean(draws,axis=0)
        noise = np.std(draws,axis=0)
        # Relative instability on the log-odds scale, then a within-month percentile.
        relative = pd.Series(noise/(mean*(1-mean)+.02),index=ids).rank(pct=True)
        n = pd.read_parquet(CACHE/f'features_{m}.parquet',columns=['n_orders']).n_orders
        for key,w in [('half',.5),('conservative',.33),('stability',.65-.4*relative)]:
            candidate = quarters+w*(mean-quarters)
            if m<4:
                results.append(dict(month=m,variant=key,**compare(clients.target.loc[ids].astype(int),candidate,baseline,n)))
            elif key==best['variant']:
                candidate.rename('score').to_frame().to_parquet(WORK/'prediction_stability_april.parquet')
        if m<4:
            pd.DataFrame(results).to_csv(ROOT/'research/results/prediction_stability.csv',index=False)
        if m==2:
            best=max(results,key=lambda r:r['ap20'])
            print('February',best,flush=True)
        if m==3:
            check=next(r for r in results if r['month']==3 and r['variant']==best['variant'])
            print('March',check,flush=True)
            if best['ap20']<=.7785233428848994 or check['ap20']<=.785118034003418:
                break


if __name__=='__main__':
    run()
