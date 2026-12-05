"""When the latest department is new, compare its timing with the last established stream."""
import numpy as np
import pandas as pd
from research.exp_department_exception import supported_prediction
from research.exp_elastic_histories import trial
from research.exp_precision_buffer import baseline
from research.exp_phrase_gate import load_cohorts
from research.exp_unseen_transitions import states


def inputs(c):
    b = states(c)
    grp = b.groupby('customer_id',sort=False)
    n = grp.size()
    freq = b.groupby(['customer_id','department']).age.transform('size')
    fresh = freq.groupby(b.customer_id).first().eq(1)
    ids = n.index[fresh & (n>=4)]
    b = b[b.customer_id.isin(ids)].copy()
    old = b[freq.loc[b.index]>=2]
    h = (c.scoring_date + pd.DateOffset(months=3) - c.scoring_date).dt.days
    def timing(rows):
        g = rows.groupby('customer_id',sort=False)
        return g.age.min(),g.age.diff().groupby(rows.customer_id).median()
    age,gap = timing(b)
    prior_age,prior_gap = timing(old)
    ids = ids.intersection(prior_gap.dropna().index)
    def clock(due):
        z = (90*due.loc[ids]/h.loc[ids]).to_numpy()[:,None]
        return pd.DataFrame(np.exp(-.5*((z-np.array([0,18,45,72,90]))/np.array([9,13,22,13,9]))**2),index=ids)
    now = clock(gap-age)
    anchored = clock(gap-prior_age)
    stream = clock(prior_gap-prior_age)
    return ids, {'new':now, 'old':stream, 'contrast':(stream-now).add_prefix('filtered_').join((anchored-now).add_prefix('anchor_'))}


def run():
    c = load_cohorts()
    jan,record,_ = baseline(c)
    ids,blocks = inputs(c)
    def predict(history,ref):
        return {key:supported_prediction(c,history,ref,ids,features,direction='signed') for key,features in blocks.items()}
    trial(c,predict,'unfamiliar_department',reference=lambda _: (jan,record))


if __name__ == '__main__':
    run()
