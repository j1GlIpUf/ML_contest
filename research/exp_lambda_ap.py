"""Boost on sampled buyer/nonbuyer swaps with exact AP@20% swap costs."""
from pathlib import Path
import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.special import expit, logit

from research.exp_receipt_dictionary import ROOT, CACHE
from research.exp_prediction_stability import bootstrap_draws
from research.rerank import compare

WORK = ROOT/'.checkpoints/round9'
RESULTS = ROOT/'research/results'


def current_score(cohort, m, fit, ids):
    table = pd.read_parquet(ROOT/f'research/oof/tail_predictions_{m}.parquet').loc[ids]
    quarters = pd.read_parquet(ROOT/f'research/oof/scores_{m}.parquet').quarters.loc[ids]
    draws = bootstrap_draws(cohort,m,fit,ids,table)
    mean = draws.mean(axis=0)
    uncertainty = pd.Series(draws.std(axis=0)/(mean*(1-mean)+.02),index=ids).rank(pct=True)
    return quarters+(.65-.4*uncertainty)*(table.lightgbm_plain-quarters)


def ap_objective(months, seed):
    rng = np.random.default_rng(seed)
    groups = [np.flatnonzero(months==m) for m in np.unique(months)]

    def objective(scores, dataset):
        y = dataset.get_label()
        grad, hess = np.zeros_like(scores), np.zeros_like(scores)
        for ids in groups:
            idx = ids[np.argsort(-scores[ids],kind='stable')]
            labels = y[idx]
            k = int(np.ceil(.2*len(idx)))
            pos, neg = np.flatnonzero(labels), np.flatnonzero(labels==0)
            # Stratify by rank to sample swaps inside the head and across its boundary.
            head_pos, head_neg = pos[pos<k], neg[neg<k]
            pairs = [(head_pos,neg), (pos,head_neg), (head_pos,head_neg)]
            for buyers, others in pairs:
                if not len(buyers) or not len(others):
                    continue
                size = 3*len(ids)
                p = rng.choice(buyers,size)
                n = rng.choice(others,size)
                i,j = np.minimum(p,n),np.maximum(p,n)
                ranks = np.arange(1,len(ids)+1)
                count = np.r_[0,labels.cumsum()]
                weighted = np.r_[0,np.cumsum(labels/ranks)]
                impact = (count[i]+1)/(i+1) + weighted[np.minimum(j,k)]-weighted[i+1]
                impact -= np.where(j<k,(1+count[j]-labels[i])/(j+1),0)
                # Undo head oversampling and scale curvature to conventional boosting units.
                weight = impact*(len(buyers)*len(others)/size)
                prob = expit(scores[idx[n]]-scores[idx[p]])
                slope = weight*prob
                curve = slope*(1-prob)
                grad[idx] += np.bincount(n,slope,len(idx))-np.bincount(p,slope,len(idx))
                hess[idx] += np.bincount(n,curve,len(idx))+np.bincount(p,curve,len(idx))
        scale = .16/max(hess.mean(),1e-8)
        return grad*scale, np.maximum(hess*scale,.005)
    return objective


def save_submission(score, name):
    sample = pd.read_csv(ROOT/'sample_submission.csv')[['customer_id']]
    sample['score'] = sample.customer_id.map(score)
    ids = pd.read_csv(ROOT/'test.csv').customer_id
    assert sample.customer_id.is_unique and len(sample)==len(ids) and set(ids)==set(sample.customer_id)
    assert sample.score.between(0,1).all()
    sample.to_csv(RESULTS/f'{name}_kaggle.csv',index=False)
    sample.to_csv(RESULTS/f'{name}_kaggle.zip',index=False,compression=dict(method='zip',archive_name=f'{name}_kaggle.csv'))


def run():
    WORK.mkdir(exist_ok=True,parents=True)
    c = pd.read_parquet(CACHE/'cohorts.parquet')
    jan = [pd.read_parquet(ROOT/f'research/oof/january_fold_{i}.parquet').quarters for i in range(5)]
    other = [pd.read_parquet(ROOT/f'research/oof/scores_{m}.parquet').quarters for m in (2,3)]
    quarters = pd.concat(jan+other)
    rows = []
    for m in (2,3,4):
        fit = c.index[c.scoring_date.dt.month<m]
        ids = c.index[c.scoring_date.dt.month==m]
        cols = pd.read_csv(RESULTS/f'tail_selected_{m}.csv').feature.tolist()
        x = pd.concat([pd.read_parquet(CACHE/f'features_{i}.parquet',columns=cols) for i in range(1,m+1)])
        control = current_score(c,m,fit,ids)
        n = pd.read_parquet(CACHE/f'features_{m}.parquet',columns=['n_orders']).n_orders
        start = logit(quarters.loc[fit].clip(.001,.999))
        data = lgb.Dataset(x.loc[fit],label=c.target.loc[fit],init_score=start)
        for name in ('lambda_ap','logloss'):
            if m==4 and name!=best['variant']:
                continue
            objective = ap_objective(c.scoring_date.loc[fit].dt.month.to_numpy(),115) if name=='lambda_ap' else 'binary'
            params = dict(objective=objective,num_threads=4,num_leaves=9,learning_rate=.035,
                          min_data_in_leaf=100,lambda_l2=18,feature_fraction=.55,verbosity=-1,seed=115)
            model = lgb.train(params,data,num_boost_round=100)
            for trees in (35,100):
                delta = model.predict(x.loc[ids],num_iteration=trees,raw_score=True,num_threads=4)
                for w in (.3,.7):
                    pred = expit(logit(control.clip(.001,.999))+w*delta)
                    if m<4:
                        rows.append(dict(month=m,variant=name,trees=trees,weight=w,**compare(c.target.loc[ids].astype(int),pred,control,n)))
                    elif trees==best['trees'] and w==best['weight']:
                        save_submission(pred,'lambda_ap')
        if m<4:
            pd.DataFrame(rows).to_csv(RESULTS/'lambda_ap.csv',index=False)
        if m==2:
            best=max(rows,key=lambda r:r['ap20'])
            print('February',best,flush=True)
        if m==3:
            check=next(r for r in rows if r['month']==3 and all(r[k]==best[k] for k in ('variant','trees','weight')))
            print('March',check,flush=True)
            if best['ap20']<=.7789070990810603 or check['ap20']<=.7852501714472186:
                break


if __name__=='__main__':
    run()
