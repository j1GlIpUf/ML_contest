"""Assess fold-local feature selection stability and averaging across tree ensembles."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from research.exp_span_clocks import ROOT
from research.rerank import compare


def learner(seed,linear=False,extra=False,columns=.5):
    return LGBMClassifier(n_estimators=270,learning_rate=.038,num_leaves=15,min_child_samples=65,
        colsample_bytree=columns,subsample=.9,subsample_freq=1,reg_lambda=8,n_jobs=4,verbosity=-1,
        random_state=seed,linear_tree=linear,linear_lambda=80,extra_trees=extra)


def run(cache,work):
    work.mkdir(exist_ok=True,parents=True)
    c=pd.read_parquet(cache/'cohorts.parquet')
    january=pd.concat([pd.read_parquet(ROOT/f'research/oof/january_fold_{i}.parquet').quarters for i in range(5)])
    quarters=pd.concat([january,*[pd.read_parquet(ROOT/f'research/oof/scores_{m}.parquet').quarters for m in [2,3,4]]])
    rows=[]
    for m in [2,3,4]:
        a=c.index[c.scoring_date.dt.month<m];b=c.index[c.scoring_date.dt.month==m]
        x=pd.concat([pd.read_parquet(cache/f'features_{i}.parquet') for i in range(1,m+1)]).replace([np.inf,-np.inf],np.nan)
        y=c.target.loc[a].astype(int)
        rank=quarters.loc[a].groupby(c.scoring_date.loc[a]).rank(pct=True)
        tail=pd.read_parquet(ROOT/f'research/oof/tail_predictions_{m}.parquet').lightgbm_plain_half.loc[b]
        for name,linear,extra in [('resampled',False,False),('linear',True,False),('random_threshold',False,True)]:
            if m==4 and name!=winner['variant']:continue
            pred=[]
            for i,(seed,pct) in enumerate(zip([43,67,79,113],[.50,.55,.60,.65])):
                dst=work/f'tree_{m}_{name}_{i}.parquet'
                if dst.exists():
                    pred.append(pd.read_parquet(dst).score.loc[b]);continue
                idx=a[rank>pct]
                selector=learner(seed,columns=.45).fit(x.loc[idx],y.loc[idx]);cols=x.columns[np.argsort(-selector.booster_.feature_importance(importance_type='gain'),kind='stable')[:160]]
                f=x[cols]
                if linear:
                    # Linear coefficients operate on comparable scales. Use
                    # training-only quantiles, with an explicit missing value.
                    quant=f.loc[a].quantile([.05,.5,.95])
                    f=((f-quant.loc[.5])/(quant.loc[.95]-quant.loc[.05]).replace(0,1)).clip(-4,4).fillna(-5)
                model=learner(seed,linear=linear,extra=extra).fit(f.loc[a],y)
                p=pd.Series(model.predict_proba(f.loc[b])[:,1],index=b,name='score')
                p.to_frame().to_parquet(dst);pred.append(p)
            ensemble=pd.concat(pred,axis=1).mean(axis=1)
            for w in [.25,.5,.75]:
                result=(1-w)*tail+w*ensemble
                if m<4:
                    rows.append(dict(month=m,variant=name,weight=w,**compare(c.target.loc[b].astype(int),result,tail,x.n_orders)))
                elif w==winner['weight']:
                    result.rename('score').to_frame().to_parquet(work/'tree_averaging_april.parquet')
            if m<4:pd.DataFrame(rows).to_csv(ROOT/'research/results/tree_averaging.csv',index=False)
        if m==2:
            winner=max(rows,key=lambda v:v['ap20']);print('February',winner,flush=True)
        if m==3:
            march=next(v for v in rows if v['month']==3 and v['variant']==winner['variant'] and v['weight']==winner['weight'])
            print('March',march,flush=True)
            if winner['ap20']<=.7785233428848994 or march['ap20']<=.785118034003418:break


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--cache',type=Path,default=Path('.checkpoints/tail6_notebook'))
    p.add_argument('--work',type=Path,default=Path('.checkpoints/round7'))
    args=p.parse_args();run(args.cache,args.work)
