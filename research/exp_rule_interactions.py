"""Learn local rank corrections using independently estimated tree-leaf effects."""
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import OneHotEncoder

from research.exp_aligned_offset import january_prior
from research.exp_lambda_ap import CACHE, ROOT, RESULTS, WORK, current_score, save_submission
from research.rerank import compare
from research.paired_validation import public_sized_comparison
from research.tail_models import importance_columns


def contrasts(reference, frame, seed):
    # Fixed random contrasts of empirical feature percentiles permit diagonal splits.
    rng = np.random.default_rng(seed)
    transformed = []
    for col in reference:
        cuts = reference[col].quantile(np.linspace(.02,.98,30)).dropna().unique()
        v = frame[col].to_numpy()
        transformed.append(np.where(np.isfinite(v),np.searchsorted(cuts,v)/max(len(cuts),1),-.4))
    x = np.column_stack(transformed).astype('float32')
    pairs = rng.integers(0,x.shape[1],(100,2))
    return np.column_stack([x,x[:,pairs[:,0]]-x[:,pairs[:,1]]])


def correction(x, ref, cal, ids, y, prior, target, seed):
    chosen = importance_columns(x.loc[ref],y.loc[ref],limit=96).index
    v = contrasts(x.loc[ref,chosen],x.loc[ref.append(cal).append(ids),chosen],seed)
    r,c = len(ref),len(cal)
    p = prior.loc[ref]
    labels = y.loc[ref] if target=='purchases' else y.loc[ref]-p
    forest = ExtraTreesRegressor(n_estimators=160,max_leaf_nodes=26,min_samples_leaf=70,
                                 max_features=.15,n_jobs=4,random_state=seed)
    forest.fit(v[:r],labels,sample_weight=.3+.7*p.to_numpy())
    leaves = forest.apply(v[r:])
    enc = OneHotEncoder(handle_unknown='ignore',dtype=np.float32)
    train = enc.fit_transform(leaves[:c])
    validation = enc.transform(leaves[c:])
    base = prior.loc[cal].to_numpy()
    curvature = (base*(1-base)).clip(.045)
    fit = Ridge(alpha=140,solver='lsqr',tol=.0005)
    fit.fit(train,(y.loc[cal]-base)/curvature,sample_weight=curvature)
    return fit.predict(validation)


def run():
    WORK.mkdir(exist_ok=True,parents=True)
    cohort = pd.read_parquet(CACHE/'cohorts.parquet')
    prior = january_prior(cohort)
    rows = []
    for m in (2,3,4):
        fit = cohort.index[cohort.scoring_date.dt.month<m]
        ids = cohort.index[cohort.scoring_date.dt.month==m]
        base = current_score(cohort,m,fit,ids)
        x = pd.concat([pd.read_parquet(CACHE/f'features_{i}.parquet') for i in range(1,m+1)])
        half = np.random.default_rng(74).random(len(fit))<.5
        for variant in ('purchases','errors'):
            if m==4 and variant!=best['variant']:
                continue
            offsets = [correction(x,fit[h],fit[~h],ids,cohort.target,prior,variant,seed)
                       for h,seed in ((half,71),(~half,73))]
            delta = np.mean(offsets,axis=0)
            for weight in (.25,.6):
                p = expit(logit(base.clip(.001,.999))+weight*delta)
                if m<4:
                    y = cohort.target.loc[ids].astype(int)
                    sim = public_sized_comparison(y,base,p,repetitions=500)
                    rows.append(dict(month=m,variant=variant,weight=weight,public_win=sim['fraction_improved'],
                                     **compare(y,p,base,x.n_orders)))
                elif weight==best['weight']:
                    save_submission(p,'rule_interactions')
        prior = pd.concat([prior,base])
        if m<4:
            pd.DataFrame(rows).to_csv(RESULTS/'rule_interactions.csv',index=False)
        if m==2:
            best=max(rows,key=lambda item:item['ap20'])
        if m==3:
            check=next(r for r in rows if r['month']==3 and r['variant']==best['variant'] and r['weight']==best['weight'])
            if best['ap20']<.7799071 or check['ap20']<.7862502 or min(best['public_win'],check['public_win'])<.70:
                break


if __name__=='__main__':
    run()
