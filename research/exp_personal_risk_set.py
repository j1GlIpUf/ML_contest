"""Replay a customer's prior receipts at the same observed inactivity as today."""
import numpy as np
from research.exp_basket_return import clock
from research.exp_family_revisits import benchmark,evaluate
from research.exp_phrase_gate import load_cohorts
from research.exp_similar_items import matrices
from research.exp_tempo_replay import features,rerank


def profile(age,counts,horizon):
    # For each older anchor, project a historical scoring cutoff by waiting
    # today's recency. Require the entire subsequent quarter to be observable.
    rec=age[0]
    anchors=np.arange(1,len(age))
    elapsed=age[anchors,None]-age[None,:]
    future=np.arange(len(age))[None,:]<anchors[:,None]
    shares=counts/counts.sum(axis=1,keepdims=True)
    similarity=np.minimum(shares[anchors],shares[0]).sum(axis=1)
    out=[]
    for band in ((1.,),(0.7,1.,1.3)):
        for weights in (np.ones(len(anchors)),similarity**2):
            hits=opps=naive_hits=naive_opps=0.
            for scale in band:
                wait=max(14,round(rec*scale))
                complete=age[anchors]-wait-horizon+1>=14
                # With multiple receipts on the same day a single anchor is
                # still valid: inactivity concerns subsequent shopping days.
                already=(future&(elapsed>0)&(elapsed<=wait-14)).any(axis=1)
                outcome=(future&(elapsed>=wait)&(elapsed<wait+horizon)).any(axis=1)
                w=weights*complete
                valid=w*~already
                hits+=valid@outcome
                opps+=valid.sum()
                naive_hits+=w@outcome
                naive_opps+=w.sum()
            posterior=(hits+1)/(opps+2)
            out.extend([np.log1p(opps/len(band)),posterior-.5,
                        posterior-(naive_hits+1)/(naive_opps+2)])
    return np.r_[clock(age,counts,horizon),out]


def run():
    c=load_cohorts()
    gates,controls=benchmark(c)
    bounds=(4,15)
    p=features(c,profile,bounds).add_prefix('risk_')
    core=p.iloc[:,:12].join(matrices(c,bounds)['receipt'])
    def trial(ex):
        x=core.join(ex)
        return lambda past,ref,gate:rerank(x,c.target,past.index,past,gate)
    evaluate(c,{'same_wait':trial(p.iloc[:,12:18]),'smoothed_wait':trial(p.iloc[:,18:])},
             'personal_risk_set',gates,controls,export_trial=True)


if __name__=='__main__':
    run()
