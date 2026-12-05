"""Look for repeatable department histories separately for adult and children's purchases."""
import numpy as np
import pandas as pd
from research.exp_department_exception import receipts_by_category,supported_prediction
from research.exp_elastic_histories import trial
from research.exp_precision_buffer import baseline
from research.exp_phrase_gate import load_cohorts


def features(c):
    raw = receipts_by_category(c)
    keys = ['customer_id','age','order_id']
    receipt = raw.groupby(keys+['gender_product']).size().unstack(fill_value=0)
    # A receipt is assigned to one stream. Exclude ambiguous recipient counts.
    unique = receipt.eq(receipt.max(axis=1),axis=0).sum(axis=1).eq(1)
    rows = receipt.idxmax(axis=1).rename('recipient').to_frame()
    rows['department'] = raw.groupby(keys+['category']).size().unstack(fill_value=0).idxmax(axis=1)
    clean = unique.groupby(level='customer_id').all()
    rows = rows.loc[clean.index[clean]].reset_index()
    all_rows = rows.groupby('customer_id',sort=False)
    span = (c.scoring_date+pd.DateOffset(months=3)-c.scoring_date).dt.days
    def phase(d):
        offsets = [-5,15,45,75,95]
        widths = [9,14,22,14,9]
        return np.nan_to_num(np.exp(-.5*((d.to_numpy()[:,None]-offsets)/widths)**2))
    usual = all_rows.age.diff().groupby(rows.customer_id).median()
    base = pd.DataFrame(phase(90*(usual-all_rows.age.min())/span.loc[usual.index]),index=usual.index)
    grouped = rows.groupby(['customer_id','recipient'],sort=False)
    rows['gap'] = grouped.age.diff()
    streams = grouped.agg(age=('age','min'),gap=('gap','median'),n=('age','size'),departments=('department','nunique')).reset_index()
    streams = streams[streams.n>=2].copy()
    count = streams.groupby('customer_id').size()
    streams = streams[streams.customer_id.isin(count.index[count>=2])].copy()
    x = pd.DataFrame(phase(90*(streams.gap-streams.age)/streams.customer_id.map(span)),index=streams.index)
    stable = streams.departments.eq(1)
    ids = streams.loc[stable,'customer_id'].unique()
    # Restrict to customers with at least one independently timed stable stream.
    x = x.loc[streams.customer_id.isin(ids)]
    streams = streams.loc[x.index]
    stable = stable.loc[x.index]
    weight = streams.n.clip(upper=6)-1
    def pooled(mask):
        mult = weight*mask
        return x.mul(mult,axis=0).groupby(streams.customer_id).sum().div(mult.groupby(streams.customer_id).sum(),axis=0)
    separate = pooled(stable)
    overall = pooled(np.ones(len(streams)))
    compare = (separate-base.loc[separate.index]).add_prefix('stable_')
    alternate = (separate-overall).add_prefix('difference_')
    return {'stable':compare, 'all_recipients':(overall-base.loc[overall.index]), 'comparison':compare.join(alternate)}


def run():
    c = load_cohorts()
    jan,record,_ = baseline(c)
    blocks = features(c)
    def predict(history,ref):
        return {key:supported_prediction(c,history,ref,x.index,x,direction='signed') for key,x in blocks.items()}
    trial(c,predict,'recipient_departments',reference=lambda _: (jan,record))


if __name__ == '__main__':
    run()
