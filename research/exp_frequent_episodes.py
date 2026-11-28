"""Forecast from globally frequent personal category sequences at any history position."""
import numpy as np
import pandas as pd

from research.exp_receipt_dictionary import CACHE, ROOT, WORK
from research.exp_span_clocks import compare_blocks


def episode_features(b, field):
    b = b.sort_values(['customer_id','age','order_id'], ascending=[True,False,True]).copy()
    g = b.groupby('customer_id')
    b['gap'] = -g.age.diff()
    b['code'] = pd.factorize(b[field],sort=True)[0]+1
    radix = b.code.max()+1
    token = b.code.copy()
    typical = g.gap.median()
    recent = g.age.min()
    position = g.cumcount()
    pieces = []
    for k in (2,3,4):
        token = token*radix + g.code.shift(k-1).fillna(0).astype(int)
        b['start'] = g.age.shift(k-1)
        eligible = b.loc[position>=k-1].assign(token=token[position>=k-1])
        by = eligible.groupby(['customer_id','token'])
        eligible['interval'] = -by.age.diff()
        stats = by.agg(n=('age','size'), end=('age','min'), start=('start','min'),
                       interval=('interval','median'), older=('age','max')).reset_index()
        for tie in ('recent','oldest'):
            col = 'end' if tie=='recent' else 'older'
            chosen = stats.sort_values(['n',col,'token'],ascending=[False,tie=='recent',True]).drop_duplicates('customer_id').set_index('customer_id')
            out = chosen[['n','end','start','interval']].copy()
            out['fraction'] = chosen.n/g.size()
            for anchor in ('end','start'):
                out['typical_'+anchor] = typical-chosen[anchor]
                out['cycle_'+anchor] = chosen.interval-chosen[anchor]
                out['center_'+anchor] = abs(out['typical_'+anchor]-45)
                out['elapsed_'+anchor] = chosen[anchor]-recent
            pieces.append(out.add_prefix(f'{field}_{k}_{tie}_'))
    return pd.concat(pieces,axis=1).astype('float32')


def run():
    cohort = pd.read_parquet(CACHE/'cohorts.parquet')
    items = pd.read_parquet(ROOT/'orders.parquet').merge(pd.read_parquet(ROOT/'products.parquet'),on='product_id')
    items = items.join(cohort.scoring_date,on='customer_id')
    items['age'] = (items.scoring_date-pd.to_datetime(items.order_date)).dt.days
    items = items[items.age>=14]
    ids = ['customer_id','age','order_id']
    first = items.drop_duplicates(ids).set_index(ids).category.rename('first')
    count = items.groupby(ids+['category']).size().rename('size').reset_index()
    mode = count.sort_values(['size','category'],ascending=[False,True]).drop_duplicates(ids).set_index(ids).category.rename('mode')
    orders = pd.concat([first,mode],axis=1).reset_index()
    features = pd.concat([episode_features(orders,field) for field in ['mode','first']],axis=1)
    WORK.mkdir(exist_ok=True,parents=True)
    compare_blocks(CACHE,WORK,cohort,features,{'mode':'^mode_', 'combined':'.'},'frequent_episodes')


if __name__=='__main__':
    run()
