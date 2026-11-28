"""Screen candidate span/anchor purchase clocks on past customers' OOF residuals."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit,logit
from sklearn.linear_model import Ridge
from research.sequence_rules import baskets
from research.exp_span_clocks import ROOT
from research.tail_models import booster
from research.rerank import compare


def clock_inputs(b):
    b=b.sort_values(['customer_id','age','order_id'],ascending=[True,False,True]).copy()
    g=b.groupby('customer_id')
    last=g['mode'].transform('last')
    prev=g['mode'].shift()
    first=g['mode'].transform('first')
    counts=b.groupby(['customer_id','mode']).age.transform('size')
    top=counts.groupby(b.customer_id).transform('max')
    tail=g.cumcount(ascending=False)
    b['transition']=prev.fillna('START')+'|'+b['mode']
    b['gap']=-g.age.diff()
    b['day_tie']=b.duplicated(['customer_id','age'])
    b['novel']=~b.duplicated(['customer_id','mode'])
    groups={'all':b.index==b.index,'year':b.age<=378,'recent6':tail<6,'recent3':tail<3,'days':~b.day_tie,
            'last_type':b['mode']==last,'other_type':b['mode']!=last,'first_type':b['mode']==first,
            'popular':counts==top,'nonpopular':counts!=top,'switch':b['mode']!=prev,'stay':b['mode']==prev,
            'from_last':prev==last,'new':b.novel,'revisit':~b.novel,'multi':b.ncats>1,'single':b.ncats==1,
            'repeat_pair':b.duplicated(['customer_id','transition']),'same_pair':b.transition==g.transition.transform('last'),
            'big':b.lines>g.lines.transform('median'),'long_gap':b.gap>g.gap.transform('median'),
            'clothes':b['mode']=='CLOTHES','footwear':b['mode']=='FOOTWEAR'}
    periods={}; anchors={};index=g.size().index
    for name,mask in groups.items():
        sub=b[mask];gg=sub.groupby('customer_id')
        delta=-gg.age.diff()
        for label,values in [('return_med',delta.groupby(sub.customer_id).median()),('return_mean',delta.groupby(sub.customer_id).mean()),
                             ('wait_med',gg.gap.median()),('return_latest',delta.groupby(sub.customer_id).last())]:
            periods[name+'_'+label]=values
        anchors[name+'_last']=gg.age.min()
        anchors[name+'_prev']=sub.loc[gg.cumcount(ascending=False)==1].set_index('customer_id').age
    for k in [2,3,4,5,7,10]:
        anchors[f'position_{k}']=b[tail==k-1].set_index('customer_id').age
        periods[f'span_{k}']=(g.age.shift(k)-b.age).groupby(b.customer_id).median()
    return pd.DataFrame(periods,index=index).astype('float32'),pd.DataFrame(anchors,index=index).astype('float32')


def band(due):
    return np.exp(-.5*((due-45)/23)**2)-.45*(np.exp(-.5*(due/9)**2)+np.exp(-.5*((due-90)/9)**2))


def select_clocks(periods,anchors,ids,residual,order_count,seed):
    p=periods.loc[ids].to_numpy();a=anchors.loc[ids].to_numpy()
    rng=np.random.default_rng(seed)
    left=rng.random(len(ids))<.5
    target=np.asarray(residual)
    candidate=[]
    for segment,mask in [('all',np.ones(len(ids),dtype=bool)),('medium',order_count.loc[ids].between(4,15).to_numpy())]:
        masks=[mask&left,mask&~left]
        for j in range(p.shape[1]):
            for factor in [.5,1.,2.]:
                due=factor*p[:,j,None]-a
                values=np.nan_to_num(band(due))
                evidence=[]
                for subset in masks:
                    v=values[subset]
                    y=target[subset]
                    cov=(y-y.mean())@v
                    evidence.append(cov/np.sqrt(25+((v-v.mean(axis=0))**2).sum(axis=0)))
                agreement=np.where(evidence[0]*evidence[1]>0,np.minimum(abs(evidence[0]),abs(evidence[1])),0)
                candidate.extend((float(score),segment,j,k,factor) for k,score in enumerate(agreement))
    # Avoid spending most columns on numerically identical sparse rules.
    chosen=[];examples=ids[:min(6000,len(ids))]
    probe_p=periods.loc[examples].to_numpy();probe_a=anchors.loc[examples].to_numpy()
    seen=set();occurrences={}
    for _,segment,j,k,factor in sorted(candidate,reverse=True):
        family=periods.columns[j].rsplit('_',1)[0]
        if occurrences.get((segment,family),0)>=10:continue
        v=np.nan_to_num(band(factor*probe_p[:,j]-probe_a[:,k]))
        if segment=='medium':v*=order_count.loc[examples].between(4,15).to_numpy()
        sig=v.round(3).tobytes()
        if sig in seen:continue
        chosen.append((segment,j,k,factor));seen.add(sig)
        occurrences[segment,family]=occurrences.get((segment,family),0)+1
        if len(chosen)==72:break
    return chosen


def run(cache,work):
    work.mkdir(exist_ok=True,parents=True)
    c=pd.read_parquet(cache/'cohorts.parquet')
    raw=pd.read_parquet(ROOT/'orders.parquet').merge(pd.read_parquet(ROOT/'products.parquet'),on='product_id',validate='many_to_one')
    raw['order_date']=pd.to_datetime(raw.order_date)
    periods=[];anchors=[]
    for date,rows in c.groupby('scoring_date'):
        p,a=clock_inputs(baskets(raw,rows.reset_index()));periods.append(p);anchors.append(a)
    periods=pd.concat(periods);anchors=pd.concat(anchors)
    count=pd.concat([pd.read_parquet(cache/f'features_{i}.parquet',columns=['n_orders']).n_orders for i in range(1,5)])
    prev=pd.concat([*[pd.read_parquet(ROOT/f'research/oof/january_fold_{i}.parquet').quarters for i in range(5)],
                    *[pd.read_parquet(ROOT/f'research/oof/tail_predictions_{m}.parquet').lightgbm_plain_half for m in range(2,5)]])
    rows=[]
    for m in [2,3,4]:
        a=c.index[c.scoring_date.dt.month<m];b=c.index[c.scoring_date.dt.month==m];ids=a.append(b)
        y=c.target.loc[a].astype(int);tail=prev.loc[b];prior=prev.loc[a]
        rules=select_clocks(periods,anchors,a,y-prior,count,79)
        extra={}
        for segment,j,k,f in rules:
            due=f*periods.iloc[:,j]-anchors.iloc[:,k]
            values=band(due)
            if segment=='medium':values=values.where(count.between(4,15))
            extra[f'{segment}_{j}_{k}_{f}']=values.fillna(0)
        z=pd.DataFrame(extra).loc[ids]
        variance=(prior*(1-prior)).clip(lower=.06)
        correction=Ridge(alpha=100).fit(z.loc[a],(y-prior)/variance,sample_weight=variance)
        adjusted=pd.Series(expit(logit(tail.clip(1e-6,1-1e-6))+.5*correction.predict(z.loc[b])),index=b)
        cols=pd.read_csv(ROOT/f'research/results/tail_selected_{m}.csv').feature.tolist()
        x=pd.concat([pd.read_parquet(cache/f'features_{i}.parquet',columns=cols) for i in range(1,m+1)]).join(z.add_prefix('symbol_'))
        tree=booster('lightgbm').fit(x.loc[a],y)
        quarters=pd.read_parquet(ROOT/f'research/oof/scores_{m}.parquet').quarters.loc[b]
        variants={'ridge':adjusted,'tree':.5*(quarters+tree.predict_proba(x.loc[b])[:,1])}
        for name,score in variants.items():
            score.rename('score').to_frame().to_parquet(work/f'clock_search_{name}_{m}.parquet')
            if m<4:
                for w in [.5,1.]:
                    rows.append(dict(month=m,variant=name,weight=w,**compare(c.target.loc[b].astype(int),w*score+(1-w)*tail,tail,count)))
                pd.DataFrame(rows).to_csv(ROOT/'research/results/clock_search.csv',index=False)
        if m==2:
            winner=max(rows,key=lambda v:v['ap20']);print('February',winner,flush=True)
        if m==3:
            march=next(v for v in rows if v['month']==3 and v['variant']==winner['variant'] and v['weight']==winner['weight'])
            print('March',march,flush=True)
            if winner['ap20']<=.7785233428848994 or march['ap20']<=.785118034003418:break
        if m==4:
            s=variants[winner['variant']]*winner['weight']+tail*(1-winner['weight'])
            s.rename('score').to_frame().to_parquet(work/'clock_search_april.parquet')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--cache',type=Path,default=Path('.checkpoints/tail6_notebook'))
    parser.add_argument('--work',type=Path,default=Path('.checkpoints/round7'))
    args=parser.parse_args();run(args.cache,args.work)
