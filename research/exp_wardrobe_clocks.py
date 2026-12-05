"""Estimate a clock for each recipient group observed in a shopper's order history."""
import numpy as np
import pandas as pd
from research.exp_basket_return import clock
from research.exp_family_revisits import benchmark, evaluate
from research.exp_personal_gap_states import ROOT
from research.exp_phrase_gate import load_cohorts
from research.exp_similar_items import matrices
from research.exp_tempo_replay import features, rerank


def stream_features(c):
    b = pd.read_parquet(ROOT/'orders.parquet',columns=['customer_id','order_id','order_date','product_id']).join(c.scoring_date,on='customer_id')
    b['age'] = (b.scoring_date-pd.to_datetime(b.order_date)).dt.days
    b = b[b.age>=14]
    n = b.groupby('customer_id').order_id.nunique()
    b = b[b.customer_id.isin(n[n.between(4,15)].index)].merge(pd.read_parquet(ROOT/'products.parquet',columns=['product_id','gender_product','category']),on='product_id',validate='many_to_one')
    outputs = {}
    for key in ['gender_product','category']:
        # A multi-category receipt can belong to several streams. Within one
        # stream it counts once regardless of how many SKUs the receipt held.
        events = b[['customer_id',key,'age','order_id']].drop_duplicates().sort_values(['customer_id','age','order_id'],ascending=[True,False,True])
        g = events.groupby(['customer_id',key])
        events['gap'] = -g.age.diff()
        runs = g.agg(n=('age','size'),last=('age','min'),period=('gap','median'),spread=('gap','std')).reset_index()
        by = runs.groupby('customer_id')
        runs['recent'] = np.exp(-(runs['last']-by['last'].transform('min'))/60)
        runs['weight'] = runs.n*runs.recent
        horizon = runs.customer_id.map((c.scoring_date+pd.DateOffset(months=3)-c.scoring_date).dt.days)
        runs['mass'] = np.exp(-.5*((runs.period-runs['last']-horizon/2)/22)**2).fillna(0)
        runs['near_edge'] = np.exp(-.5*(np.minimum(abs(runs.period-runs['last']),abs(runs.period-runs['last']-horizon))/12)**2).fillna(0)
        runs['short_mass'] = runs.mass*runs.n.between(2,3)
        runs['reliable'] = runs.mass*np.exp(-runs.spread.fillna(45)/45)
        out = pd.DataFrame(index=by.size().index)
        for col in ['mass','near_edge','short_mass','reliable']:
            out[col] = (runs[col]*runs.weight).groupby(runs.customer_id).sum() / by.weight.sum()
        out['short_peak'] = by.short_mass.max()
        out['missed_period'] = (runs['last']>1.5*runs.period).groupby(runs.customer_id).mean()
        out['share_repeated'] = runs.n.gt(1).groupby(runs.customer_id).mean()
        outputs[key] = out.add_prefix(key+'_')
    return outputs


def run():
    c=load_cohorts()
    gates,controls=benchmark(c)
    bounds=(4,15)
    core=features(c,clock,bounds).add_prefix('clock_').join(matrices(c,bounds)['receipt'])
    sub=stream_features(c)
    def trial(extra):
        x=core.join(extra)
        assert np.isfinite(x.to_numpy()).all()
        return lambda past,ref,gate:rerank(x,c.target,past.index,past,gate)
    evaluate(c,{'gender':trial(sub['gender_product']),'department':trial(sub['category']),
                'combined':trial(sub['gender_product'].join(sub['category']))},
             'wardrobe_clocks',gates,controls,export_trial=True)


if __name__=='__main__':
    run()
