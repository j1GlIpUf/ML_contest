"""Distinguish similar items in a basket from purchases spanning different needs."""
import numpy as np
import pandas as pd

from research.exp_personal_gap_states import ROOT
from research.exp_phrase_gate import evaluate, load_cohorts


def matrices(c, order_range=(7,15)):
    b = pd.read_parquet(ROOT/'orders.parquet').join(c.scoring_date,on='customer_id')
    b['age'] = (b.scoring_date-pd.to_datetime(b.order_date)).dt.days
    b = b[b.age>=14]
    n = b.groupby('customer_id').order_id.nunique()
    b = b[b.customer_id.isin(n[n.between(*order_range)].index)].merge(pd.read_parquet(ROOT/'products.parquet'),on='product_id',validate='many_to_one')
    visits = b[['customer_id','age','order_id']].drop_duplicates().sort_values(['customer_id','age','order_id'])
    gaps = visits.groupby('customer_id').age.diff()
    visits['trip'] = (gaps.isna()|gaps.gt(3)).cumsum()
    b = b.merge(visits,on=['customer_id','age','order_id'],validate='many_to_one')
    outputs = {}
    for key in ['order_id','trip']:
        keys = ['customer_id',key]
        item_group = keys+['category2','gender_product','brand']
        families = b.groupby(item_group,dropna=False).agg(n=('product_id','nunique'),low=('paid_price','min'),
                                                          high=('paid_price','max'),age=('age','min'))
        # Pairs represent distinct SKUs. Similar prices and a shared catalog
        # family are observable; size choice and item returns are unobserved.
        families['pairs'] = families.n*(families.n-1)/2
        families['near'] = families.pairs*(families.high<=1.25*families.low)
        baskets = families.groupby(level=keys).agg(unique_skus=('n','sum'),pairs=('pairs','sum'),near=('near','sum'),
                                                   age=('age','min'),families=('n','size')).reset_index()
        tot = (baskets.unique_skus*(baskets.unique_skus-1)/2).clip(lower=1)
        baskets['pair_share'] = baskets.pairs/tot
        baskets['near_share'] = baskets.near/tot
        baskets['extra_share'] = 1-baskets.families/baskets.unique_skus
        baskets = baskets.sort_values(['customer_id','age',key])
        g = baskets.groupby('customer_id')
        cols = ['pair_share','near_share','extra_share']
        long = g[cols].mean()
        recent = g.head(3).groupby('customer_id')[cols].mean()
        df = long.join(g[cols].first().add_suffix('_last')).join((recent-long).add_suffix('_change'))
        df['recent_near'] = np.exp(-baskets.loc[baskets.near>0].groupby('customer_id').age.min()/90).reindex(df.index,fill_value=0.)
        outputs[key] = df
    return {'receipt':outputs['order_id'], 'receipt_and_trip':outputs['order_id'].join(outputs['trip'].add_prefix('trip_'))}


if __name__=='__main__':
    cohort = load_cohorts()
    evaluate(cohort,matrices(cohort),'similar_items')
