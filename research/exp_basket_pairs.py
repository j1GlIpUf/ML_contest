"""Fit basket features on local buyer/nonbuyer pairs in the actual reranking band."""
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit

from research.exp_basket_return import clock
from research.exp_family_revisits import benchmark, evaluate
from research.exp_phrase_gate import load_cohorts
from research.exp_similar_items import matrices
from research.exp_tempo_replay import features


def coefficients(c,x,past):
    contrasts, offsets, weights = [],[],[]
    rng = np.random.default_rng(693)
    for _,g in past.groupby(c.scoring_date.loc[past.index]):
        ids = g.sort_values(ascending=False,kind='stable').index
        ranks = np.arange(len(ids))
        eligible = np.flatnonzero(ids.isin(x.index)&(ranks>=1500)&(ranks<7500))
        # Mix neighbours in the existing ranking with more distant pairs.
        left = rng.integers(0,len(eligible),len(eligible)*48)
        radius = rng.choice([50,150,500,1500],len(left))
        right = left+np.rint(rng.uniform(-1,1,len(left))*radius).astype(int)
        valid = (right>=0)&(right<len(eligible))
        i,j = eligible[left[valid]],eligible[right[valid]]
        y = c.target.loc[ids].to_numpy()
        keep = (y[i]!=y[j])&(np.minimum(i,j)<5000)
        i,j = i[keep],j[keep]
        pos,neg = np.where(y[i]==1,i,j),np.where(y[i]==0,i,j)
        a,b = np.minimum(i,j),np.maximum(i,j)
        # Exact AP numerator change for swapping a buyer and a nonbuyer,
        # including the original labels of buyers between their ranks.
        count = np.r_[0,y.cumsum()]
        cumulative = np.r_[0,np.cumsum(y/(ranks+1))]
        gain = ((count[a]+1)/(a+1) + cumulative[np.minimum(b,5000)]-cumulative[a+1]
                -np.where(b<5000,(1+count[b]-y[a])/(b+1),0.))
        design = x.reindex(ids).to_numpy()
        initial = logit(g.loc[ids].clip(.001,.999)).to_numpy()
        contrasts.append(design[pos]-design[neg])
        offsets.append(initial[pos]-initial[neg])
        weights.append(gain*len(eligible)/gain.sum())
    d = np.vstack(contrasts)
    z,w = np.concatenate(offsets),np.concatenate(weights)
    def loss(beta):
        margin = z+d@beta
        return w@np.logaddexp(0,-margin)+8*(beta@beta), 16*beta-d.T@(w*expit(-margin))
    fit = minimize(loss,np.zeros(x.shape[1]),jac=True,method='L-BFGS-B')
    if not fit.success:
        raise RuntimeError(fit.message)
    return fit.x


def run():
    c = load_cohorts()
    gates,controls = benchmark(c)
    bounds = (4,15)
    x = features(c,clock,bounds).add_prefix('clock_').join(matrices(c,bounds)['receipt'])
    cache = {}
    def recipe(weight):
        def predict(past,control,gate):
            if len(past) not in cache:
                cache[len(past)] = coefficients(c,x,past)
            slots = gate.index[gate.rank(ascending=False,method='first').between(1501,7500)].intersection(x.index)
            pair_score = logit(gate.loc[slots].clip(.001,.999))+x.loc[slots]@cache[len(past)]
            adjusted = (1-weight)*logit(control.loc[slots].clip(.001,.999))+weight*pair_score
            p = control.copy()
            p.loc[adjusted.sort_values(kind='stable').index] = np.sort(control.loc[slots].to_numpy())
            return p
        return predict
    evaluate(c,{'blend_25':recipe(.25),'blend_50':recipe(.5),'pair_only':recipe(1.)},'basket_pairs',gates,controls)


if __name__=='__main__':
    run()
