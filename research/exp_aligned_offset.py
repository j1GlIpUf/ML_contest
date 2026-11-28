"""Cross-fit a two-component January prior before learning an error correction."""
import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.special import expit, logit

from research.exp_fragile_history import features
from research.exp_lambda_ap import CACHE, ROOT, RESULTS, WORK, current_score, save_submission
from research.rerank import compare
from research.tail_models import booster, importance_columns


def january_prior(c):
    x = pd.read_parquet(CACHE/'features_1.parquet')
    parts = []
    for i in range(5):
        path = WORK/f'january_aligned_{i}.parquet'
        if not path.exists():
            prior = pd.read_parquet(ROOT/f'research/oof/january_fold_{i}.parquet').quarters
            fit = x.index[~x.index.isin(prior.index)]
            y = c.target.loc[fit].astype(int)
            # Select within this fit only. A shallow pilot scores its own fit rows
            # to identify high-propensity examples for the importance estimator.
            pilot = booster('lightgbm').set_params(n_estimators=65).fit(x.loc[fit],y)
            scores = pilot.predict_proba(x.loc[fit])[:,1]
            high = fit[scores>=np.quantile(scores,.60)]
            cols = importance_columns(x.loc[high],y.loc[high]).index
            model = booster('lightgbm').fit(x.loc[fit,cols],y)
            new = model.predict_proba(x.loc[prior.index,cols])[:,1]
            # Use the mean gate weight. Fold-held customers supply no target
            # information for either component of their starting probability.
            p = .55*prior+.45*new
            p.rename('score').to_frame().to_parquet(path)
        parts.append(pd.read_parquet(path).score)
    full = pd.concat(parts)
    assert full.index.is_unique and set(full.index)==set(x.index)
    return full


def run():
    WORK.mkdir(exist_ok=True,parents=True)
    c = pd.read_parquet(CACHE/'cohorts.parquet')
    prior = january_prior(c)
    extra = features(c)
    rows = []
    for m in (2,3,4):
        fit = c.index[c.scoring_date.dt.month<m]
        ids = c.index[c.scoring_date.dt.month==m]
        gate = current_score(c,m,fit,ids)
        if m==4:
            prev = pd.read_csv(RESULTS/'fragile_history_kaggle.csv').set_index('customer_id').score.loc[ids]
        else:
            prev = pd.read_parquet(WORK/f'fragility_combined_{m}.parquet').score.loc[ids]
        names = pd.read_csv(RESULTS/f'tail_selected_{m}.csv').feature.tolist()
        x = pd.concat([pd.read_parquet(CACHE/f'features_{i}.parquet',columns=names) for i in range(1,m+1)]).join(extra)
        orders = pd.read_parquet(CACHE/f'features_{m}.parquet',columns=['n_orders']).n_orders
        data = lgb.Dataset(x.loc[fit],label=c.target.loc[fit],init_score=logit(prior.loc[fit].clip(.001,.999)))
        model = lgb.train(dict(objective='binary',verbosity=-1,num_threads=4,num_leaves=9,
                          min_data_in_leaf=100,learning_rate=.035,feature_fraction=.55,lambda_l2=18,seed=115),
                          data,num_boost_round=35)
        correction = model.predict(x.loc[ids],raw_score=True,num_threads=4)
        score = expit(logit(gate.clip(.001,.999))+.7*correction)
        for w in (.5,1.):
            pred = (1-w)*prev+w*score
            if m<4:
                rows.append(dict(month=m,weight=w,**compare(c.target.loc[ids].astype(int),pred,prev,orders)))
            elif w==best['weight']:
                save_submission(pred,'aligned_offset')
        prior = pd.concat([prior,gate])
        if m<4:
            pd.DataFrame(rows).to_csv(RESULTS/'aligned_offset.csv',index=False)
        if m==2:
            best=max(rows,key=lambda r:r['ap20'])
        if m==3:
            check=next(r for r in rows if r['month']==3 and r['weight']==best['weight'])
            if best['ap20']<=.7793466600259571 or check['ap20']<=.7859863681273977:
                break


if __name__=='__main__':
    run()
