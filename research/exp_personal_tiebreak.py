"""Resolve tied receipt departments using the shopper's other receipts."""
import numpy as np
import pandas as pd
from research.exp_ambiguous_baskets import forecasts
from research.exp_department_exception import receipts_by_category, supported_prediction
from research.exp_department_extension import confirmation
from research.exp_elastic_histories import trial
from research.exp_phrase_gate import load_cohorts


def features(c):
    raw = receipts_by_category(c)
    counts = raw.groupby(['customer_id','age','order_id','category']).size().unstack(fill_value=0)
    width = counts.shape[1]
    # The same priority order applies to every receipt in a simulated history.
    rng = np.random.default_rng(112)
    priorities = rng.uniform(size=(48,1,width))
    dates = c.scoring_date
    horizons = (dates + pd.DateOffset(months=3) - dates).dt.days
    tied = counts.eq(counts.max(axis=1),axis=0).sum(axis=1).gt(1)
    n = counts.groupby(level='customer_id').size()
    keep = n.between(4,30) & tied.groupby(level='customer_id').any()
    groups = counts.loc[keep.index[keep]].groupby(level='customer_id',sort=False)
    personal, neutral, ids = [], [], []
    for customer, orders in groups:
        volume = orders.to_numpy()
        ages = orders.index.get_level_values('age').to_numpy()
        allowed = volume==volume.max(axis=1,keepdims=True)
        other = volume.sum(axis=0)-volume
        fixed = forecasts(ages,volume.argmax(axis=1)[None,:],horizons.loc[customer])[0]
        neutral_state = np.where(allowed,priorities,-1).argmax(axis=2)
        personal_state = np.where(allowed,other+priorities,-1).argmax(axis=2)
        for out,state in [(neutral,neutral_state),(personal,personal_state)]:
            v = forecasts(ages,state,horizons.loc[customer])
            out.append(np.r_[v.mean(axis=0)-fixed,v.std(axis=0)])
        ids.append(customer)
    return pd.DataFrame(personal,index=ids),pd.DataFrame(neutral,index=ids)


def run():
    c = load_cohorts()
    personal, neutral = features(c)
    blocks = {'personal':personal, 'neutral':neutral, 'contrast':personal-neutral}
    def predict(history,ref):
        return {name:supported_prediction(c,history,ref,x.index,x,direction='signed') for name,x in blocks.items()}
    trial(c,predict,'personal_tiebreak',reference=confirmation)


if __name__ == '__main__':
    run()
