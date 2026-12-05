"""Account for basket purpose when transferring waiting times between matched categories."""
import numpy as np
import pandas as pd

from research.exp_basket_return import clock
from research.exp_family_revisits import benchmark, evaluate
from research.exp_phrase_gate import load_cohorts
from research.exp_personal_gap_states import ROOT
from research.exp_similar_items import matrices
from research.exp_tempo_replay import features, rerank


def context_features(c,order_range):
    v = pd.read_parquet(ROOT/'orders.parquet').join(c.scoring_date,on='customer_id')
    v['age'] = (v.scoring_date-pd.to_datetime(v.order_date)).dt.days
    v = v[v.age>=14]
    n = v.groupby('customer_id').order_id.nunique()
    v = v[v.customer_id.isin(n[n.between(*order_range)].index)].merge(pd.read_parquet(ROOT/'products.parquet'),on='product_id',validate='many_to_one')
    keys = ['customer_id','age','order_id']
    families = v.groupby(keys+['category2','gender_product','brand']).agg(
        distinct=('product_id','nunique'),low=('paid_price','min'),high=('paid_price','max'))
    families['pairs'] = families.distinct*(families.distinct-1)/2
    families['similar'] = families.pairs*(families.high<=1.25*families.low)
    t = families.groupby(level=keys).agg(items=('distinct','sum'),near=('similar','sum'),families=('distinct','size'))
    count = v.groupby(keys+['category']).size().unstack(fill_value=0)
    t['category'] = count.idxmax(axis=1)
    t['price'] = np.log1p(v.groupby(keys).paid_price.median())
    t = t.sort_index()
    ids,start = np.unique(t.index.get_level_values('customer_id'),return_index=True)
    ages = t.index.get_level_values('age').to_numpy()
    states = pd.factorize(t.category)[0]
    shape = np.column_stack([np.log1p(t['items']),t['near'].gt(0),1-t.families/t['items'],t.price])
    dates = c.scoring_date.loc[ids]
    horizons = (dates+pd.DateOffset(months=3)-dates).dt.days.to_numpy()
    output = []
    for a,z,h in zip(start,np.r_[start[1:],len(t)],horizons):
        age,cat,vec = ages[a:z],states[a:z],shape[a:z]
        typical = np.median(np.diff(age))
        values = []
        for depth in (1,2,3):
            pos = np.arange(1,len(age)-depth+1)
            j = pos[:,None]+np.arange(depth)
            match = np.all(cat[j]==cat[:depth],axis=1)
            distance = np.abs(vec[j]-vec[:depth]).mean(axis=1)
            shape_w = np.exp(-distance[:,:3]@np.array([1.,1.5,1.]))
            price_w = np.exp(-distance[:,3]*1.5)
            d1 = age[pos]-age[pos-1]-age[0]
            d2 = typical-age[pos-1]
            for w in (match*shape_w,match*shape_w*price_w):
                norm = 1+w.sum()
                values.extend([np.log1p(w.sum()),w@np.exp(-.5*((d1-h/2)/22)**2)/norm,
                               w@np.exp(-.5*((d2-h/2)/22)**2)/norm])
        output.append(values)
    return pd.DataFrame(output,index=ids).add_prefix('context_')


def run():
    c = load_cohorts()
    gates,controls = benchmark(c)
    bounds=(4,15)
    clocks = features(c,clock,bounds).add_prefix('clock_')
    item = matrices(c,bounds)['receipt']
    core = clocks.join(item)
    contexts = context_features(c,bounds)
    # Explicit interactions measure whether a recurrence forecast carries more
    # weight for shoppers who repeatedly choose several substitutable items.
    fractions = item[['near_share','extra_share','near_share_last','extra_share_change']]
    interactions = pd.concat([clocks.iloc[:,2:11].mul(val,axis=0).add_prefix(key+'_') for key,val in fractions.items()],axis=1)
    def recipe(extra):
        x = core.join(extra)
        assert np.isfinite(x.to_numpy()).all()
        return lambda past,ref,gate:rerank(x,c.target,past.index,past,gate)
    evaluate(c,{'interactions':recipe(interactions),'context':recipe(contexts),
                'joint':recipe(interactions.join(contexts))},'receipt_context',gates,controls)


if __name__=='__main__':
    run()
