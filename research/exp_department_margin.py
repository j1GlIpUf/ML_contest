"""Isolate the record-making correction and test whether receipt plurality margins modify it."""
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from research.exp_department_exception import receipts_by_category
from research.exp_elastic_histories import trial
from research.exp_family_revisits import benchmark
from research.exp_phrase_gate import load_cohorts


def run():
    c = load_cohorts()
    _,original = benchmark(c)
    raw = receipts_by_category(c)
    keys = ['customer_id','age','order_id']
    v = raw.groupby(keys+['category']).size().unstack(fill_value=0)
    ordered = np.sort(v.to_numpy(),axis=1)
    margin = (ordered[:,-1]-ordered[:,-2])/ordered[:,-1]
    uncertainty = pd.Series(1-margin,index=v.index).groupby(level='customer_id').max()
    def predict(history,ref):
        m = c.scoring_date.loc[ref.index[0]].month
        old = original[m].loc[ref.index]
        prior = logit(ref.clip(.001,.999))
        existing = prior-logit(old.clip(.001,.999))
        u = uncertainty.loc[ref.index]
        weights = {'uniform':np.ones(len(ref)), 'tie_only':u.eq(1).astype(float), 'by_margin':u}
        methods = {}
        for name, modifier in weights.items():
            active = (existing.abs()>1e-12) & (modifier>0)
            pred = ref.copy()
            pred[active] = expit((prior+(.825/.65-1)*existing*modifier)[active])
            methods[name] = pred
        return methods
    trial(c,predict,'department_margin')


if __name__ == '__main__':
    run()
