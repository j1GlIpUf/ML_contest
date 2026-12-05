"""Derive receipt departments after collapsing similar SKUs into a single choice."""
import numpy as np
import pandas as pd

from research.exp_basket_return import clock
from research.exp_family_revisits import benchmark, evaluate
from research.exp_personal_gap_states import ROOT
from research.exp_phrase_gate import load_cohorts
from research.exp_similar_items import matrices
from research.exp_tempo_replay import rerank


def clocks(c):
    b = pd.read_parquet(ROOT/'orders.parquet').join(c.scoring_date,on='customer_id')
    b['age'] = (b.scoring_date-pd.to_datetime(b.order_date)).dt.days
    b = b[b.age>=14]
    n = b.groupby('customer_id').order_id.nunique()
    b = b[b.customer_id.isin(n[n.between(4,15)].index)].merge(pd.read_parquet(ROOT/'products.parquet'),on='product_id',validate='many_to_one')
    keys = ['customer_id','age','order_id','category']
    family = b.groupby(keys+['brand','category2','gender_product']).agg(
        skus=('product_id','nunique'),low=('paid_price','min'),high=('paid_price','max'),lines=('product_id','size'))
    family['needs'] = np.where(family.high<=1.25*family.low,1,family.skus)
    family['families'] = 1
    counts = family.groupby(level=keys).sum()[['lines','needs','families']].unstack(fill_value=0).sort_index()
    ages = counts.index.get_level_values('age').to_numpy()
    ids,start = np.unique(counts.index.get_level_values('customer_id'),return_index=True)
    dt = c.scoring_date.loc[ids]
    h = (dt+pd.DateOffset(months=3)-dt).dt.days.to_numpy()
    outputs = {}
    for key in ['lines','needs','families']:
        matrix = counts[key].to_numpy()
        rows = [clock(ages[a:z],matrix[a:z],horizon) for a,z,horizon in zip(start,np.r_[start[1:],len(counts)],h)]
        outputs[key] = pd.DataFrame(rows,index=ids)
    return outputs


def run():
    c = load_cohorts()
    gates,controls = benchmark(c)
    blocks = clocks(c)
    receipts = matrices(c,(4,15))['receipt']
    base = blocks['lines'].add_prefix('clock_').join(receipts)
    def recipe(extra):
        x = base.join(extra)
        return lambda past,ref,gate:rerank(x,c.target,past.index,past,gate)
    # Contrasts vanish identically when consolidation leaves all categories unchanged.
    variants = {key:recipe((blocks[key]-blocks['lines']).iloc[:,:11].add_prefix(key+'_'))
                for key in ['needs','families']}
    evaluate(c,variants,'distinct_needs',gates,controls)


if __name__=='__main__':
    run()
