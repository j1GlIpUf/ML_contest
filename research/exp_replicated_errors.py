"""Select signals whose conditional forecast error replicates across halves of fit."""
import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.special import expit, logit

from research.exp_fragile_history import features
from research.exp_lambda_ap import CACHE, ROOT, RESULTS, WORK, current_score, save_submission
from research.rerank import compare


def select(frame, labels, prior):
    # Include an explicit bin for missing values. Centring per prior-score band
    # removes a global calibration shift that any correlated feature could imitate.
    rng = np.random.default_rng(411)
    half = rng.random(len(frame))<.5
    error = labels-prior
    bands = pd.qcut(prior,10,labels=False,duplicates='drop')
    error = (error-error.groupby(bands).transform('mean')).to_numpy()
    weight = .25+.75*(prior.rank(pct=True).to_numpy()>.6)
    sample = rng.choice(len(frame),min(1800,len(frame)),replace=False)
    marginals = []
    proxies = []
    for name in frame:
        v = frame[name].to_numpy()
        ok = np.isfinite(v)
        if ok.sum()<50 or np.nanmin(v[ok])==np.nanmax(v[ok]):
            continue
        cuts = np.unique(np.quantile(v[ok],np.linspace(.1,.9,9)))
        bins = np.where(ok,1+np.searchsorted(cuts,v),0)
        # Multiply two independently estimated residual means for each bin.
        a = np.bincount(bins[half],weight[half]*error[half],12)
        b = np.bincount(bins[~half],weight[~half]*error[~half],12)
        counts = np.bincount(bins,weight,12)
        marginals.append((name,(a*b/(counts+80)).sum()))
        z = bins[sample].astype(float)
        z -= z.mean()
        proxies.append(z/(np.linalg.norm(z)+1e-6))
    z = np.stack(proxies)
    score = np.array([s for _,s in marginals])
    selected = []
    for _ in range(min(72,len(score))):
        j = int(score.argmax())
        if score[j]<=0:
            break
        selected.append(marginals[j][0])
        score *= 1-(z@z[j])**2
        score[j] = 0
    return selected


def run():
    WORK.mkdir(exist_ok=True,parents=True)
    c = pd.read_parquet(CACHE/'cohorts.parquet')
    extra = features(c)
    jan = [pd.read_parquet(ROOT/f'research/oof/january_fold_{i}.parquet').quarters for i in range(5)]
    prior = pd.concat(jan+[pd.read_parquet(ROOT/f'research/oof/scores_{m}.parquet').quarters for m in (2,3)])
    rows = []
    for m in (2,3,4):
        fit = c.index[c.scoring_date.dt.month<m]
        ids = c.index[c.scoring_date.dt.month==m]
        gate = current_score(c,m,fit,ids)
        raw = pd.concat([pd.read_parquet(CACHE/f'features_{i}.parquet') for i in range(1,m+1)]).join(extra)
        core = pd.read_csv(RESULTS/f'tail_selected_{m}.csv').feature.tolist()
        cols = select(raw.loc[fit],c.target.loc[fit],prior.loc[fit])
        if m==4:
            prev = pd.read_csv(RESULTS/'fragile_history_kaggle.csv').set_index('customer_id').score.loc[ids]
        else:
            prev = pd.read_parquet(WORK/f'fragility_combined_{m}.parquet').score.loc[ids]
        for variant,names in [('replicated',cols),('joint',list(dict.fromkeys(core+cols)))]:
            if m==4 and variant!=best['variant']:
                continue
            x = raw[names]
            model = lgb.train(dict(objective='binary',verbosity=-1,num_threads=4,num_leaves=9,min_data_in_leaf=100,
                              learning_rate=.035,feature_fraction=.55,lambda_l2=18,seed=115),
                              lgb.Dataset(x.loc[fit],label=c.target.loc[fit],init_score=logit(prior.loc[fit].clip(.001,.999))),num_boost_round=35)
            delta = model.predict(x.loc[ids],raw_score=True,num_threads=4)
            pred = .5*prev+.5*expit(logit(gate.clip(.001,.999))+.7*delta)
            if m<4:
                rows.append(dict(month=m,variant=variant,**compare(c.target.loc[ids].astype(int),pred,prev,raw.n_orders)))
                pred.rename('score').to_frame().to_parquet(WORK/f'replicated_{variant}_{m}.parquet')
            else:
                save_submission(pred,'replicated_errors')
        if m<4:
            pd.DataFrame(rows).to_csv(RESULTS/'replicated_errors.csv',index=False)
        if m==2:
            best=max(rows,key=lambda r:r['ap20'])
        if m==3:
            check=next(r for r in rows if r['month']==3 and r['variant']==best['variant'])
            if best['ap20']<=.7793466600259571 or check['ap20']<=.7859863681273977:
                break


if __name__=='__main__':
    run()
