"""Forecast successive positions in a recurring multi-department shopping cycle."""
import numpy as np
import pandas as pd
from research.exp_department_exception import supported_prediction
from research.exp_elastic_histories import trial
from research.exp_phrase_gate import load_cohorts
from research.exp_unseen_transitions import states


def inputs(c):
    b = states(c)
    b['code'] = pd.Categorical(b.department).codes
    horizon = (c.scoring_date + pd.DateOffset(months=3) - c.scoring_date).dt.days
    rows = []
    for customer, orders in b.groupby('customer_id', sort=False):
        age = orders.age.to_numpy()
        if len(age) < 4:
            continue
        category = orders.code.to_numpy()
        choices = []
        # Newest first. Check at least one full, repeated multi-department
        # block; a shorter primitive block wins when support is identical.
        for k in range(2, min(len(age)//2, 6)+1):
            if np.unique(category[:k]).size < 2:
                continue
            mismatch = np.flatnonzero(category[k:] != category[:-k])
            span = int(mismatch[0]) if len(mismatch) else len(age)-k
            if span >= k:
                choices.append((span / k, -k, span))
        if not choices:
            continue
        repetitions, negative_k, span = max(choices)
        k = -negative_k
        # Estimate cycle duration only along the recent repeated suffix.
        periods = age[k:k+span] - age[:span]
        cycle = np.median(periods)
        times = cycle - age[:k]
        h = horizon.loc[customer]
        def mass(dates):
            return np.exp(-.5*((90*dates/h-45)/21)**2)
        peaks = mass(times)
        edges = np.exp(-.5*(np.minimum(abs(times), abs(h-times))/10)**2)
        ordinary = mass(np.median(np.diff(age))-age[0])
        step = cycle/k
        rows.append((customer, peaks.max(), peaks.mean(), peaks[-1], edges.max(),
                     peaks.max()-ordinary, mass(step-age[0]), np.log1p(repetitions),
                     np.exp(-np.median(abs(periods-cycle))/(15+cycle*.15)), k))
    return pd.DataFrame(rows,columns=['customer_id','best','average','next','edge','contrast',
                                      'per_step','support','consistency','lag']).set_index('customer_id')


def run():
    c = load_cohorts()
    frame = inputs(c)
    base = frame[['best','average','next','edge','contrast','per_step']]
    confidence = frame.consistency*(1-1/(1+frame.support))
    weighted = base.mul(confidence,axis=0)
    def predict(history,ref):
        return {'all_cycles': supported_prediction(c,history,ref,frame.index,weighted,direction='signed'),
                'alternating': supported_prediction(c,history,ref,frame.index[frame.lag.eq(2)],base,direction='signed')}
    trial(c,predict,'repeating_rounds')


if __name__ == '__main__':
    run()
