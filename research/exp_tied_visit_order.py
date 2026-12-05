"""Integrate over the unobserved ordering of same-day receipts with different departments."""
import numpy as np
import pandas as pd
from research.exp_ambiguous_baskets import forecasts
from research.exp_department_exception import supported_prediction
from research.exp_elastic_histories import trial
from research.exp_phrase_gate import load_cohorts
from research.exp_unseen_transitions import states


def features(c):
    b = states(c)
    b['code'] = pd.Categorical(b.department).codes
    days = b.groupby(['customer_id','age']).code.nunique()
    ids = days[days>1].index.get_level_values(0).unique()
    horizon = (c.scoring_date+pd.DateOffset(months=3)-c.scoring_date).dt.days
    rows, membership = [], []
    for customer, orders in b[b.customer_id.isin(ids)].groupby('customer_id',sort=False):
        if len(orders)<4:
            continue
        age = orders.age.to_numpy()
        state = orders.code.to_numpy()
        initial = forecasts(age,state[None,:],horizon.loc[customer])[0]
        # Randomize only within exact date ties. Random keys depend only on
        # row positions and history length so no customer identifier is a feature.
        rng = np.random.default_rng(9000+len(age))
        perm = (age[None,:]+rng.uniform(size=(48,len(age)))*.5).argsort(axis=1)
        varied = forecasts(age,state[perm],horizon.loc[customer])
        rows.append(np.r_[varied.mean(axis=0)-initial,varied.std(axis=0)])
        membership.append(customer)
    x = pd.DataFrame(rows,index=membership)
    return x


def run():
    c = load_cohorts()
    x = features(c)
    def predict(history,ref):
        half = x.shape[1]//2
        return {key:supported_prediction(c,history,ref,x.index,block,direction='signed')
                for key,block in {'mean_shift':x.iloc[:,:half],'plus_uncertainty':x}.items()}
    trial(c,predict,'tied_visit_order')


if __name__ == '__main__':
    run()
