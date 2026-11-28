"""Approximate additive RBF kernels over groups of selected customer features."""
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.linear_model import Ridge
from sklearn.preprocessing import QuantileTransformer
from threadpoolctl import threadpool_limits

from research.exp_receipt_dictionary import CACHE, ROOT, WORK
from research.rerank import compare


def basis(x,fit,seed):
    scale = QuantileTransformer(n_quantiles=100,subsample=None)
    scale.fit(x[fit])
    v = np.nan_to_num(scale.transform(x),nan=-.35).astype('float32')
    rng = np.random.default_rng(seed)
    blocks = []
    for j in range(80):
        # Combine highly ranked anchors with other, less common signals. Alternate
        # between local groups of three and wider groups of eight descriptors.
        d = 3 if j%2 else 8
        cols = rng.choice(v.shape[1],size=d,replace=False,p=np.arange(1,v.shape[1]+1)**(-.65)/sum(np.arange(1,v.shape[1]+1)**(-.65)))
        omega = rng.normal(size=(d,20)).astype('float32')*(4.5/np.sqrt(d))
        phase = rng.uniform(0,2*np.pi,20).astype('float32')
        blocks.append(np.cos(v[:,cols] @ omega+phase))
    return np.column_stack(blocks)/np.sqrt(20)


def run():
    cohort = pd.read_parquet(CACHE/'cohorts.parquet')
    month = cohort.scoring_date.dt.month
    jan = [pd.read_parquet(ROOT/f'research/oof/january_fold_{i}.parquet').quarters for i in range(5)]
    later = [pd.read_parquet(ROOT/f'research/oof/tail_predictions_{m}.parquet').lightgbm_plain_half for m in [2,3,4]]
    prior = pd.concat(jan+later).loc[cohort.index]
    rows = []
    for m in (2,3,4):
        valid = month<=m
        fit = month[valid].to_numpy()<m
        ids = cohort.index[month==m]
        p = prior[month<m].clip(.001,.999)
        y = cohort.target[month<m].to_numpy()
        cols = pd.read_csv(ROOT/f'research/results/tail_selected_{m}.csv').feature.tolist()
        x = pd.concat([pd.read_parquet(CACHE/f'features_{i}.parquet',columns=cols) for i in range(1,m+1)]).loc[cohort.index[valid]]
        matrix = basis(x.to_numpy(),fit,163)
        n = pd.read_parquet(CACHE/f'features_{m}.parquet',columns=['n_orders']).n_orders
        var = (p*(1-p)).clip(lower=.06).to_numpy()
        for alpha in (4.,40.):
            model = Ridge(alpha=alpha,solver='cholesky')
            model.fit(matrix[fit],(y-p.to_numpy())/var,sample_weight=var)
            correction = model.predict(matrix[~fit])
            for w in (.25,.65):
                score = expit(logit(prior.loc[ids].clip(.001,.999))+w*correction)
                if m<4:
                    rows.append(dict(month=m,variant=alpha,weight=w,**compare(cohort.target.loc[ids].astype(int),score,prior.loc[ids],n)))
                elif alpha==best['variant'] and w==best['weight']:
                    score.rename('score').to_frame().to_parquet(WORK/'local_similarity_april.parquet')
        if m<4:
            pd.DataFrame(rows).to_csv(ROOT/'research/results/local_similarity.csv',index=False)
        if m==2:
            best=max(rows,key=lambda r:r['ap20'])
        if m==3:
            check=next(r for r in rows if r['month']==3 and r['variant']==best['variant'] and r['weight']==best['weight'])
            print(best,check,flush=True)
            if best['ap20']<=.7785233428848994 or check['ap20']<=.785118034003418:
                break


if __name__=='__main__':
    WORK.mkdir(exist_ok=True,parents=True)
    with threadpool_limits(limits=1):
        run()
