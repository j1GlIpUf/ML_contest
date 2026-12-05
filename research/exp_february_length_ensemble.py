"""Combine independent tree-family evidence with basket recurrence for long histories."""
import numpy as np
import pandas as pd
from scipy.special import expit,logit

from research.exp_basket_return import clock
from research.exp_family_revisits import benchmark
from research.exp_february_consensus import candidates
from research.exp_phrase_gate import load_cohorts
from research.exp_personal_gap_states import ROOT,OOF,RESULTS,score
from research.exp_similar_items import matrices
from research.exp_tempo_replay import features,rerank
from research.paired_validation import compare_predictions


def run():
    c=load_cohorts()
    gates,controls=benchmark(c)
    bounds=(4,10**6)
    x=features(c,clock,bounds).add_prefix('clock_').join(matrices(c,bounds)['receipt'])
    long_ids=x.index[np.rint(7*np.exp(x['clock_11']))>=16]
    past=pd.concat([pd.read_parquet(OOF/f'january_fold_{i}.parquet').quarters for i in range(5)])
    rows=[]
    for m in (2,3,4):
        gate,control=gates[m],controls[m]
        weighted=candidates(control,m)['weighted']
        full=rerank(x,c.target,past.index,past,gate)
        slots=gate.index[gate.rank(ascending=False,method='first').between(1501,7500)].intersection(long_ids)
        extended=control.copy()
        extended.loc[full.loc[slots].sort_values(kind='stable').index]=np.sort(control.loc[slots].to_numpy())
        tree_delta=logit(weighted.clip(.001,.999))-logit(control.clip(.001,.999))
        grades={'weighted':weighted,'separate':expit(logit(extended.clip(.001,.999))+tree_delta.where(~extended.index.isin(long_ids),0.)),
                'both':expit(logit(extended.clip(.001,.999))+tree_delta)}
        if m==2:
            shuffled=np.random.default_rng(8091).permutation(control.index)
            discovery,check=shuffled[:15000],shuffled[15000:]
            winner=max(grades,key=lambda name:score(c.target.loc[discovery],grades[name].loc[discovery])[0])
            slices={'selection':discovery,'check':check,'full':control.index}
        elif m==3:
            slices={'full':control.index}
        else:
            s=pd.read_csv(ROOT/'sample_submission.csv')
            s['score']=s.customer_id.map(grades[winner])
            assert len(s)==25000 and s.customer_id.is_unique and set(s.customer_id)==set(control.index) and s.score.between(0,1).all()
            s.to_csv(RESULTS/'february_length_ensemble_kaggle.csv',index=False)
            break
        for split,ix in slices.items():
            for name in (grades if split=='selection' else [winner]):
                y=c.target.loc[ix]
                ap,buyers=score(y,grades[name].loc[ix])
                lo,hi=compare_predictions(y,control.loc[ix],grades[name].loc[ix],repetitions=800)
                rows.append(dict(month=m,split=split,variant=name,chosen=name==winner,ap20=ap,buyers=buyers,
                                 delta=ap-score(y,control.loc[ix])[0],ci_low=lo,ci_high=hi))
        past=pd.concat([past,gate])
    report=pd.DataFrame(rows)
    report.to_csv(RESULTS/'february_length_ensemble.csv',index=False)
    print(report.to_string(index=False))


if __name__=='__main__':
    run()
