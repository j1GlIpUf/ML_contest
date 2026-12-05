"""Model whether separate recipient purchase cycles agree about the forecast quarter."""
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
    rows = receipt.idxmax(axis=1).rename('recipient').to_frame()
    rows['confident'] = receipt.eq(receipt.max(axis=1),axis=0).sum(axis=1).eq(1)
    rows['department'] = raw.groupby(keys+['category']).size().unstack(fill_value=0).idxmax(axis=1)
    rows = rows.reset_index()
    all_rows = rows.groupby('customer_id',sort=False)
    h = (c.scoring_date+pd.DateOffset(months=3)-c.scoring_date).dt.days
    whole_gap = all_rows.age.diff().groupby(rows.customer_id).median()
    whole = ((whole_gap-all_rows.age.min())*90/h.loc[whole_gap.index])
    grouped = rows.groupby(['customer_id','recipient'],sort=False)
    rows['interval'] = grouped.age.diff()
    streams = grouped.agg(age=('age','min'),period=('interval','median'),n=('age','size'),cats=('department','nunique')).reset_index()
    streams = streams[streams.n>=2].copy()
    enough = streams.groupby('customer_id').n.size().ge(2)
    has_stable = streams.cats.eq(1).groupby(streams.customer_id).any()
    keep = enough & has_stable & all_rows.confident.all().reindex(enough.index)
    streams = streams[streams.customer_id.isin(keep.index[keep])]
    who = streams.customer_id
    due = 90*(streams.period-streams.age)/who.map(h)
    def curve(days):
        return np.exp(-.5*((days-45)/21)**2)
    centre = curve(due)
    # Discount a date supported by a single previous interval towards the
    # timing estimate for the shopper as a whole.
    reliability = (streams.n-1)/(streams.n+1)
    hit = reliability*centre + (1-reliability)*who.map(curve(whole))
    by = hit.groupby(who)
    global_hit = curve(whole).reindex(by.size().index)
    p_any = 1-(1-hit).groupby(who).prod()
    joint = hit.groupby(who).prod()
    spread = (due.groupby(who).max()-due.groupby(who).min()).abs()
    frame = pd.DataFrame({'union':p_any-global_hit, 'all':joint-global_hit**by.size(),
                          'range':by.max()-by.min(), 'sync':np.exp(-.5*(spread/19)**2)*by.mean(),
                          'peak':by.max()-global_hit,'average':by.mean()-global_hit})
    return frame


def run():
    c = load_cohorts()
    jan,record,_ = baseline(c)
    x = features(c)
    blocks = {'union':x[['union','all']], 'synchrony':x[['range','sync','average']], 'joint':x}
    def predict(history,ref):
        return {key:supported_prediction(c,history,ref,x.index,block,direction='signed') for key,block in blocks.items()}
    trial(c,predict,'recipient_overlap',reference=lambda _: (jan,record))


if __name__ == '__main__':
    run()
