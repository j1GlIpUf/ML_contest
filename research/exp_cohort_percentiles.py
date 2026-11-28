"""Align behavioral clocks to customer percentiles within each scoring cohort."""
import numpy as np
import pandas as pd
import lightgbm as lgb
from scipy.special import expit, logit

from research.exp_aligned_offset import january_prior
from research.exp_lambda_ap import CACHE, RESULTS, WORK, current_score, save_submission
from research.paired_validation import public_sized_comparison
from research.rerank import compare


def relative_clocks(raw, counts):
    bands = pd.cut(counts,[0,1,3,6,15,np.inf],labels=False)
    timed = [col for col in raw if any(key in col for key in ('age','recency','due','gap','center','closest','period'))]
    clock = raw[timed]
    # Percentiles depend only on the observable histories of a single snapshot.
    return {'month':clock.rank(pct=True).add_prefix('pct_'),
            'similar':clock.groupby(bands).rank(pct=True).add_prefix('pct_')}


def run():
    WORK.mkdir(exist_ok=True,parents=True)
    c = pd.read_parquet(CACHE/'cohorts.parquet')
    prior = january_prior(c)
    rows = []
    for m in (2,3,4):
        cols = pd.read_csv(RESULTS/f'tail_selected_{m}.csv').feature.tolist()
        blocks, month_rank, similar_rank = [], [], []
        for i in range(1,m+1):
            frame = pd.read_parquet(CACHE/f'features_{i}.parquet',columns=list(dict.fromkeys(cols+['n_orders'])))
            ranks = relative_clocks(frame[cols],frame.n_orders)
            blocks.append(frame[cols])
            month_rank.append(ranks['month'])
            similar_rank.append(ranks['similar'])
        core = pd.concat(blocks)
        fit,ids = c.index[c.scoring_date.dt.month<m],c.index[c.scoring_date.dt.month==m]
        base = current_score(c,m,fit,ids)
        counts = frame.n_orders
        for variant,extra in [('month',month_rank),('similar',similar_rank)]:
            if m==4 and variant!=best['variant']:
                continue
            x = core.join(pd.concat(extra))
            train = lgb.Dataset(x.loc[fit],label=c.target.loc[fit],init_score=logit(prior.loc[fit].clip(.001,.999)))
            model = lgb.train(dict(objective='binary',num_threads=4,num_leaves=9,min_data_in_leaf=100,
                                   learning_rate=.035,feature_fraction=.55,lambda_l2=18,verbosity=-1,seed=115),train,num_boost_round=55)
            p = expit(logit(base.clip(.001,.999))+.6*model.predict(x.loc[ids],raw_score=True,num_threads=4))
            if m<4:
                y = c.target.loc[ids].astype(int)
                sim = public_sized_comparison(y,base,p,repetitions=500)
                rows.append(dict(month=m,variant=variant,public_win=sim['fraction_improved'],**compare(y,p,base,counts)))
            else:
                save_submission(p,'cohort_percentiles')
        prior = pd.concat([prior,base])
        if m<4:
            pd.DataFrame(rows).to_csv(RESULTS/'cohort_percentiles.csv',index=False)
        if m==2:
            best=max(rows,key=lambda r:r['ap20'])
        if m==3:
            check=next(r for r in rows if r['month']==3 and r['variant']==best['variant'])
            if best['ap20']<.7799071 or check['ap20']<.7862502 or min(best['public_win'],check['public_win'])<.70:
                break


if __name__=='__main__':
    run()
