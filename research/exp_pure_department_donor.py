"""Use independent all-one-department shoppers to estimate purchase odds for mixed receipts with one leader."""
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold
from research.exp_department_exception import receipts_by_category
from research.exp_elastic_histories import trial
from research.exp_phrase_gate import load_cohorts


def data(c):
    raw = receipts_by_category(c)
    keys = ['customer_id','age','order_id']
    bins = raw.groupby(keys+['category']).size().unstack(fill_value=0)
    b = bins.idxmax(axis=1).rename('department').reset_index().sort_values(keys)
    g = b.groupby('customer_id',sort=False)
    n = g.size()
    age = g.age.min()
    gap = g.age.diff().groupby(b.customer_id).median()
    entry = g.age.max()
    h = c.scoring_date+pd.DateOffset(months=3)-c.scoring_date
    d = (90*(gap-age)/h.dt.days).reindex(n.index)
    any_mixed = raw.groupby('customer_id').category.nunique().gt(1)
    target = n.index[(n>=4)&g.department.nunique().eq(1)&any_mixed]
    donor = n.index[(n>=4)&~any_mixed]
    centers = np.array([-160,-80,-40,-20,-8,0,8,18,35,55,72,82,90,98,110,135,180,270])
    widths = np.array([65,30,18,12,7,6,7,10,14,14,10,7,6,7,12,18,30,65])
    phase = np.exp(-.5*((d.to_numpy()[:,None]-centers)/widths)**2)
    timing = np.column_stack([np.log1p(age)-4,np.log1p(gap)-4,np.log(n)-1.5,np.log1p(entry)-5])
    x = pd.DataFrame(np.nan_to_num(np.column_stack([phase,timing])),index=n.index)
    return donor,target,x,d


def predictor(c):
    donor, target, x, due = data(c)
    def predict(history,ref):
        untouched = history.index.intersection(donor)
        focal = history.index.intersection(target)
        hold = ref.index.intersection(target)
        def model(ids):
            return LogisticRegression(C=2,max_iter=400).fit(x.loc[ids],c.target.loc[ids]).decision_function(x.loc[hold])
        native = model(untouched)
        joint_fit = untouched.append(focal)
        combined = model(joint_fit)
        repeats = [model(joint_fit[a]) for a,_ in KFold(6,shuffle=True,random_state=241).split(joint_fit)]
        se = np.sqrt(5*np.var(repeats,axis=0))
        initial = logit(ref.loc[hold].clip(.001,.999)).to_numpy()
        # Agreement with an independently defined donor population guards
        # against a high fitted rate due to a handful of mixed-basket buyers.
        trust = expit((100-np.abs(due.loc[hold].to_numpy()-45))/12)
        variants = {}
        for name, expert in [('donor',native),('combined',combined),('agreement',np.minimum(native,combined))]:
            pred = ref.copy()
            shift = np.maximum(0,expert-initial-se)
            pred.loc[hold] = expit(initial+.35*trust*shift)
            variants[name] = pred
        return variants
    return predict


def run():
    c = load_cohorts()
    trial(c,predictor(c),'pure_department_donor')


if __name__ == '__main__':
    run()
