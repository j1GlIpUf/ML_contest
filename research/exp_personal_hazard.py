"""Estimate customer-level purchase propensity from censored, covariate-adjusted waiting times."""
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.model_selection import KFold
from research.exp_department_exception import receipts_by_category, supported_prediction
from research.exp_elastic_histories import trial
from research.exp_phrase_gate import load_cohorts

EDGES = np.array([0,2,7,14,30,60,100,160,250,365,550,950])


def intervals(c):
    raw = receipts_by_category(c)
    keys = ['customer_id','age']
    b = raw.groupby(keys).agg(value=('paid_price','sum'),units=('product_id','size'),orders=('order_id','nunique'),
                              discount=('discount_percent','mean'),brands=('brand','nunique')).reset_index()
    b = b.sort_values(keys,ascending=[True,False]).reset_index(drop=True)
    g = b.groupby('customer_id',sort=False)
    b['month_count'] = g.cumcount()+1
    b['lifetime'] = g.age.transform('first')-b.age
    b['gap'] = -g.age.diff()
    b['pace'] = b.lifetime/(b.month_count-1).replace(0,np.nan)
    b['previous_gap'] = g.gap.shift()
    b['recent_rate'] = (g.age.shift(3)-b.age)/3
    b['relative_value'] = b.value/(1+g.value.cumsum()/b.month_count)
    future = g.age.shift(-1)
    b['event'] = future.notna()
    b['duration'] = (b.age-future.fillna(14)).astype(int)
    cols = ['value','units','orders','discount','brands','month_count','lifetime','gap','pace',
            'previous_gap','recent_rate','relative_value']
    return b,cols


def encode(c,b,cols,source,query):
    train = b[b.customer_id.isin(source)].copy()
    held = b[b.customer_id.isin(query)].copy()
    x = train[cols].to_numpy(dtype='float32')
    duration = train.duration.to_numpy()
    events = train.event.to_numpy()
    xs,ys,ws = [],[],[]
    for left,right in zip(EDGES[:-1],EDGES[1:]):
        ix = np.flatnonzero(duration>left)
        length = np.minimum(duration[ix]-left,right-left)
        xs.append(np.column_stack([x[ix],np.full(len(ix),left,dtype='float32')]))
        ys.append((events[ix] & (duration[ix]<=right))/length)
        ws.append(length)
    model = LGBMRegressor(objective='poisson', n_estimators=90, num_leaves=12, min_child_samples=180,
                          learning_rate=.065,reg_lambda=15,n_jobs=4,verbosity=-1,random_state=282)
    model.fit(np.concatenate(xs),np.concatenate(ys),sample_weight=np.concatenate(ws))
    hx = held[cols].to_numpy(dtype='float32')
    terminal = ~held.event.to_numpy()
    last = held.loc[terminal].set_index('customer_id')
    dates = c.scoring_date.loc[last.index]
    horizon = (dates+pd.DateOffset(months=3)-dates).dt.days.to_numpy()
    observed = np.zeros(len(held))
    blind = np.zeros(len(last))
    quarter = blind.copy()
    age = last.age.to_numpy()
    for left,right in zip(EDGES[:-1],EDGES[1:]):
        rate = model.predict(np.column_stack([hx,np.full(len(hx),left,dtype='float32')]),num_threads=4)
        exposure = (held.duration.to_numpy()-left).clip(0,right-left)
        observed += rate*exposure
        blind += rate[terminal]*(np.minimum(age-1,right)-np.maximum(age-14,left)).clip(min=0)
        quarter += rate[terminal]*(np.minimum(age+horizon-1,right)-np.maximum(age-1,left)).clip(min=0)
    accumulated = pd.Series(observed,index=held.customer_id).groupby(level=0).sum().loc[last.index].to_numpy()
    shape = 4+last.month_count.to_numpy()-1
    posterior_rate = 4+accumulated
    p0 = np.exp(-blind)*(-np.expm1(-quarter))
    survival = (1+blind/posterior_rate)**(-shape)
    until_end = (1+(blind+quarter)/posterior_rate)**(-shape)
    personalized = survival-until_end
    return pd.DataFrame({'population':p0,'personalized':personalized,'contrast':personalized-p0,
                         'frailty':np.log(shape/posterior_rate).clip(-2,2),'blind':1-survival},index=last.index)


def run():
    c = load_cohorts()
    b,cols = intervals(c)
    month = c.scoring_date.dt.month
    jan = c.index[month==1]
    splits = [(jan[a],jan[d]) for a,d in KFold(3,shuffle=True,random_state=481).split(jan)]
    splits.extend((c.index[month<m],c.index[month==m]) for m in (2,3,4))
    x = pd.concat([encode(c,b,cols,fit,hold) for fit,hold in splits],verify_integrity=True).loc[c.index]
    assert np.isfinite(x.to_numpy()).all()
    ids = b.groupby('customer_id').size().loc[lambda n:n>=3].index
    def predict(history,ref):
        blocks = {'population':x[['population']], 'personalized':x[['population','contrast','frailty','blind']]}
        return {key:supported_prediction(c,history,ref,ids,frame,direction='signed') for key,frame in blocks.items()}
    trial(c,predict,'personal_hazard')


if __name__ == '__main__':
    run()
