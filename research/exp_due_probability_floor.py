"""Estimate a lower repeat probability for very short histories at the same due date."""
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from research.exp_department_extension import confirmation
from research.exp_elastic_histories import trial
from research.exp_personal_gap_states import ROOT
from research.exp_phrase_gate import load_cohorts


def features(c):
    b = pd.read_parquet(ROOT / 'orders.parquet', columns=['customer_id','order_id','order_date']).drop_duplicates('order_id')
    b['age'] = (b.customer_id.map(c.scoring_date)-pd.to_datetime(b.order_date)).dt.days
    b = b[b.age >= 14].sort_values(['customer_id','age','order_id'])
    g = b.groupby('customer_id')
    gap = g.age.diff().groupby(b.customer_id).median()
    horizon = (c.scoring_date+pd.DateOffset(months=3)-c.scoring_date).dt.days
    due = (gap-g.age.min()) * 90 / horizon
    return pd.DataFrame({'n':g.size(), 'due':due, 'gap':gap})


def floor(train,hold,labels,base,ref,context):
    pred = ref.copy()
    for start in range(0,len(hold),100):
        batch = hold.iloc[start:start+100]
        def distance(col,scale):
            return ((batch[col].to_numpy()[:,None]-train[col].to_numpy())/scale)**2
        dist = distance('due',4.5)
        if context == 'pace':
            dist += ((np.log1p(batch.gap.to_numpy()[:,None])-np.log1p(train.gap.to_numpy()))/.85)**2
        if context == 'initial':
            dist += ((logit(ref.loc[batch.index].clip(.01,.99)).to_numpy()[:,None]
                      -logit(base.clip(.01,.99)).to_numpy())/1.1)**2
        w = np.exp(-.5*dist)
        # Borrow some evidence from histories with the other order count.
        w *= np.where(batch.n.to_numpy()[:,None]==train.n.to_numpy(),1.,.4)
        mass = w.sum(axis=1)
        p = (w @ labels.to_numpy() + 1)/(mass+2)
        n_eff = mass**2 / np.maximum((w*w).sum(axis=1),1e-10)
        # Wilson lower bound with two effective prior observations and one-sided z=1.64.
        z = 1.64
        size = n_eff+2
        lower = (p+z*z/(2*size)-z*np.sqrt(p*(1-p)/size+z*z/(4*size**2)))/(1+z*z/size)
        prior = logit(ref.loc[batch.index].clip(.001,.999))
        shift = np.maximum(0,logit(lower.clip(.001,.999))-prior)
        pred.loc[batch.index] = expit(prior+.45*shift)
    return pred


def run():
    c = load_cohorts()
    x = features(c)
    members = x.index[x.n.between(2,3) & x.due.between(-15,105)]
    def predict(history,ref):
        earlier = history.index.intersection(members)
        hold = ref.index.intersection(members)
        return {key:floor(x.loc[earlier],x.loc[hold],c.target.loc[earlier],history.loc[earlier],ref,key)
                for key in ('phase','pace','initial')}
    trial(c,predict,'due_probability_floor',reference=confirmation)


if __name__ == '__main__':
    run()
