"""Model weekly purchase activity as a latent regime which customers can leave and re-enter."""
import numpy as np
import pandas as pd

from research.exp_family_revisits import benchmark, evaluate
from research.exp_personal_gap_states import ROOT, OOF
from research.exp_phrase_gate import load_cohorts
from research.exp_price_lattice import calibrated


def observations(c):
    b = pd.read_parquet(ROOT/'orders.parquet',columns=['customer_id','order_date']).drop_duplicates()
    age = (b.customer_id.map(c.scoring_date)-pd.to_datetime(b.order_date)).dt.days
    valid = age>=14
    weeks = ((age[valid]-14)//7).to_numpy()
    ids = c.index.get_indexer(b.loc[valid,'customer_id'])
    width = weeks.max()+1
    w = np.zeros((len(c),width),dtype=np.int8)
    w[ids,width-1-weeks]=1
    assert (w.sum(axis=1)>0).all()
    # Condition on the first purchase; its week can be only partially observed.
    w[np.arange(width)[None,:]<w.argmax(axis=1)[:,None]]=-1
    return w


def forward(w,initial,transition,emit):
    n,t=w.shape
    alpha=np.empty((t,n,len(initial)),dtype=float)
    scale=np.ones((t,n))
    for k,outcome in enumerate(w.T):
        active=(w[:,k-1]>=0) if k else np.zeros(n,dtype=bool)
        a=np.broadcast_to(initial,(n,len(initial))).copy()
        if active.any():
            emission=np.where(outcome[active,None]==1,emit,1-emit)
            a[active]=(alpha[k-1,active]@transition)*emission
            scale[k,active]=a[active].sum(axis=1)
            a[active]/=scale[k,active,None]
        alpha[k]=a
    return alpha,scale


def fit_regimes(w,switching):
    initial=np.full(3,1/3)
    emit=np.array([.012,.075,.32])
    trans=(np.array([[.97,.028,.002],[.018,.955,.027],[.003,.067,.93]])
           if switching else np.eye(3))
    for _ in range(12):
        alpha,scale=forward(w,initial,trans,emit)
        beta=np.ones_like(alpha[-1])
        starts=np.zeros(3)
        mass=np.zeros(3)
        buys=np.zeros(3)
        moves=np.zeros((3,3))
        for k in range(w.shape[1]-1,-1,-1):
            o=w[:,k]
            prev=(w[:,k-1]>=0) if k else np.zeros(len(o),dtype=bool)
            gamma=alpha[k]*beta
            gamma/=gamma.sum(axis=1,keepdims=True)
            starts+=gamma[(o>=0)&~prev].sum(axis=0)
            mass+=gamma[prev].sum(axis=0)
            buys+=gamma[prev&(o==1)].sum(axis=0)
            if k:
                nxt=(np.where(o[:,None]==1,emit,1-emit)*beta)/scale[k,:,None]
                if switching:
                    moves+=trans*(alpha[k-1,prev].T@nxt[prev])
                beta=nxt@trans.T
                beta[~prev]=1
        initial=(starts+1)/(starts.sum()+3)
        emit=(buys+1)/(mass+2)
        if switching:
            moves+=np.eye(3)*2+.01
            trans=moves/moves.sum(axis=1,keepdims=True)
    return initial,trans,emit


def encode(w,model):
    initial,trans,emit=model
    pieces=[]
    for start in range(0,len(w),2000):
        obs=w[start:start+2000]
        a,_=forward(obs,initial,trans,emit)
        final=a[-1]
        at_start=final@np.linalg.matrix_power(trans,2)
        # Two unobserved weeks, then approximately 13 weeks in a quarter.
        empty=trans*(1-emit)
        no_buy=at_start@np.linalg.matrix_power(empty,13)@np.ones(len(emit))
        no_month=at_start@np.linalg.matrix_power(empty,4)@np.ones(len(emit))
        mean=final@emit
        last_month=a[-5]@emit
        pieces.append(np.column_stack([final,1-no_buy,1-no_month,mean-last_month,
                                       -(final*np.log(final.clip(1e-12))).sum(axis=1)]))
    return np.vstack(pieces)


def run():
    c=load_cohorts()
    gates,controls=benchmark(c)
    jan=pd.concat([pd.read_parquet(OOF/f'january_fold_{i}.parquet').quarters for i in range(5)])
    baseline=pd.concat([jan,controls[2],controls[3]])
    w=observations(c)
    def recipe(switching):
        def predict(past,control,gate):
            fit=c.index.get_indexer(past.index)
            rng=np.random.default_rng(763)
            subset=rng.choice(fit,min(7500,len(fit)),replace=False)
            model=fit_regimes(w[subset],switching)
            ids=past.index.append(control.index)
            x=pd.DataFrame(encode(w[c.index.get_indexer(ids)],model),index=ids)
            return calibrated(x,c,baseline)(past,control,gate)
        return predict
    evaluate(c,{'static':recipe(False),'switching':recipe(True)},'weekly_regimes',gates,controls)


if __name__=='__main__':
    run()
