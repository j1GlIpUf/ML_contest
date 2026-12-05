"""Combine a wider reranking band with a centered cross-group basket correction."""
import numpy as np
from scipy.special import expit,logit
from sklearn.linear_model import Ridge

from research.exp_basket_return import clock
from research.exp_family_revisits import benchmark,evaluate
from research.exp_phrase_gate import load_cohorts
from research.exp_similar_items import matrices
from research.exp_tempo_replay import features


def run():
    c=load_cohorts()
    gates,controls=benchmark(c)
    bounds=(4,15)
    x=features(c,clock,bounds).add_prefix('clock_').join(matrices(c,bounds)['receipt'])
    def predict(past,control,gate):
        fit=past.index.intersection(x.index)
        prior=past.loc[fit]
        variance=(prior*(1-prior)).clip(lower=.025)
        model=Ridge(alpha=16).fit(x.loc[fit],(c.target.loc[fit]-prior)/variance,
                                   sample_weight=variance*(.3+.7*expit((prior-.55)*12)))
        ranks=gate.rank(ascending=False,method='first')
        ids=gate.index[ranks.between(750,10000)].intersection(x.index)
        offsets=model.predict(x.loc[ids])
        raw=logit(gate.loc[ids].clip(.001,.999))+.7*offsets
        pred=gate.copy()
        pred.loc[raw.sort_values(kind='stable').index]=np.sort(gate.loc[ids].to_numpy())
        # Estimate only the new feature model's expected correction on training
        # customers. The cross-group move then reflects individual evidence.
        grid=np.linspace(0,1,51)
        w=np.exp(-.5*((prior.to_numpy()[:,None]-grid)/.04)**2)
        mean=(model.predict(x.loc[fit])@w)/w.sum(axis=0).clip(1e-8)
        free=raw-.7*np.interp(gate.loc[ids],grid,mean)
        # Keep the original group's score scale near the edges of the band.
        weight=.5*np.minimum(1,np.minimum((ranks.loc[ids]-750)/750,(10000-ranks.loc[ids])/2500))
        pred.loc[ids]=expit((1-weight)*logit(pred.loc[ids].clip(.001,.999))+weight*free)
        return pred
    evaluate(c,{'tapered_transfer':predict},'basket_transfer',gates,controls,export_trial=True)


if __name__=='__main__':
    run()
