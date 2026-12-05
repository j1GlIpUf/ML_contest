"""Select a January-trained correction on 60% of February and check the locked choice."""
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.linear_model import Ridge

from research.exp_family_revisits import benchmark
from research.exp_personal_gap_states import ROOT, OOF, RESULTS, score
from research.exp_phrase_gate import load_cohorts
from research.paired_validation import compare_predictions


def inputs(c):
    raw = pd.read_parquet(ROOT/'orders.parquet').join(c.scoring_date,on='customer_id')
    raw['age'] = (raw.scoring_date-pd.to_datetime(raw.order_date)).dt.days
    raw = raw[raw.age>=14]
    b = raw.groupby(['customer_id','age','order_id']).agg(
        price=('paid_price','median'),discount=('discount_percent','mean'),
        loyalty=('loyalty_percent','mean')).reset_index()
    b['price'] = np.log1p(b.price)
    b[['discount','loyalty']] /= 100
    g = b.groupby('customer_id')
    n,age = g.size().loc[c.index],g.age.min().loc[c.index]
    # Soft neighbourhoods avoid sharp jumps at integer cutoffs.
    def radial(values,centers,width):
        return np.exp(-.5*((np.log(values.to_numpy()[:,None])-np.log(centers))/width)**2)
    order_basis = radial(n,[2,4,6,9,14,24,45],.31)
    age_basis = radial(age,[20,35,55,80,120,190,300],.40)
    surface = pd.DataFrame((order_basis[:,:,None]*age_basis[:,None,:]).reshape(len(n),-1),index=c.index)
    cols=['price','discount','loyalty']
    avg=g[cols].mean()
    recent=g.head(3).groupby('customer_id')[cols].mean()
    spend=avg.join((recent-avg).add_suffix('_change')).join(g[cols].first().add_suffix('_last')).loc[c.index]
    return surface,spend,n


def predict(c, surface, spend, n, past, ref):
    ids,hold=past.index,ref.index
    p=past.clip(.001,.999)
    var=(p*(1-p)).clip(lower=.035)
    weights=var*(.3+.7*expit((p-.55)*12))
    y=(c.target.loc[ids]-p)/var
    local=Ridge(alpha=15).fit(surface.loc[ids],y,sample_weight=weights)
    center=spend.loc[ids].mean()
    scale=spend.loc[ids].std().clip(lower=.01)
    z=((spend-center)/scale).clip(-4,4)
    money=Ridge(alpha=150).fit(z.loc[ids],y,sample_weight=weights)
    delta=local.predict(surface.loc[hold])
    price_delta=money.predict(z.loc[hold])
    active=n.loc[hold].between(4,15).to_numpy()
    raw=logit(ref.clip(.001,.999))
    return {'baseline':ref,'smooth_count_recency':expit(raw+.45*delta),
            'medium_price':expit(raw+.35*price_delta*active),
            'joint':expit(raw+.30*(delta+price_delta*active))}


def run():
    c=load_cohorts()
    _,controls=benchmark(c)
    surface,spend,n=inputs(c)
    jan=pd.concat([pd.read_parquet(OOF/f'january_fold_{i}.parquet').quarters for i in range(5)])
    past=jan
    rows=[]
    for m in (2,3,4):
        ref=controls[m]
        preds=predict(c,surface,spend,n,past,ref)
        if m==2:
            shuffled=np.random.default_rng(8091).permutation(ref.index)
            selection,check=shuffled[:15000],shuffled[15000:]
            winner=max(preds,key=lambda k:score(c.target.loc[selection],preds[k].loc[selection])[0])
            slices={'selection':selection,'check':check,'full':ref.index}
        elif m==3:
            slices={'full':ref.index}
        else:
            if winner!='baseline':
                sample=pd.read_csv(ROOT/'sample_submission.csv')
                sample['score']=sample.customer_id.map(preds[winner])
                assert len(sample)==25000 and sample.customer_id.is_unique and set(sample.customer_id)==set(ref.index)
                assert sample.score.between(0,1).all()
                sample.to_csv(RESULTS/'february_focus_kaggle.csv',index=False)
            break
        for split,ix in slices.items():
            for name in (preds if split=='selection' else ['baseline',winner]):
                if name=='baseline' and winner=='baseline' and split!='selection' and any(
                    r['month']==m and r['split']==split for r in rows):
                    continue
                y=c.target.loc[ix]
                ap,buyers=score(y,preds[name].loc[ix])
                lo,hi=compare_predictions(y,ref.loc[ix],preds[name].loc[ix],repetitions=800)
                rows.append(dict(month=m,split=split,variant=name,chosen=name==winner,ap20=ap,buyers=buyers,
                          delta=ap-score(y,ref.loc[ix])[0],ci_low=lo,ci_high=hi))
        past=pd.concat([past,ref])
    report=pd.DataFrame(rows)
    report.to_csv(RESULTS/'february_focus.csv',index=False)
    print(report[report.chosen].to_string(index=False))


if __name__=='__main__':
    run()
