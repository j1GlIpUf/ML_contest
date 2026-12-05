"""Use auxiliary trees preferentially where LightGBM's bootstrap fits disagree."""
import numpy as np
import pandas as pd
from scipy.special import expit,logit
from research.exp_family_revisits import benchmark
from research.exp_february_consensus import candidates
from research.exp_personal_gap_states import ROOT,OOF,RESULTS,score
from research.exp_phrase_gate import load_cohorts
from research.paired_validation import compare_predictions


def run():
    c=load_cohorts()
    gates,controls=benchmark(c)
    rows=[]
    for m in (2,3,4):
        gate,control=gates[m],controls[m]
        q=pd.read_parquet(OOF/f'scores_{m}.parquet').quarters.loc[gate.index]
        tree=pd.read_parquet(OOF/f'tail_predictions_{m}.parquet').lightgbm_plain.loc[gate.index]
        # Recover the bootstrap percentile already encoded by stability_gate.
        # If both components agree, the mixture gives no identifiable weight.
        weight=(gate-q)/(tree-q).where((tree-q).abs()>1e-8)
        uncertainty=((.65-weight)/.4).fillna(.5).clip(0,1)
        raw=logit(control.clip(.001,.999))
        delta=logit(candidates(control,m)['weighted'].clip(.001,.999))-raw
        variants={'uniform':expit(raw+delta),
                  'uncertain':expit(raw+delta*uncertainty*2),
                  'uncertain_only':expit(raw+delta*(2*uncertainty-1).clip(lower=0)*2)}
        if m==2:
            shuffled=np.random.default_rng(8091).permutation(control.index)
            discovery,check=shuffled[:15000],shuffled[15000:]
            winner=max(variants,key=lambda name:score(c.target.loc[discovery],variants[name].loc[discovery])[0])
            slices={'selection':discovery,'check':check,'full':control.index}
        elif m==3:
            slices={'full':control.index}
        else:
            s=pd.read_csv(ROOT/'sample_submission.csv')
            s['score']=s.customer_id.map(variants[winner])
            assert len(s)==25000 and s.customer_id.is_unique and set(s.customer_id)==set(control.index) and s.score.between(0,1).all()
            s.to_csv(RESULTS/'february_uncertain_trees_kaggle.csv',index=False)
            break
        for split,ix in slices.items():
            for name in (variants if split=='selection' else [winner]):
                y=c.target.loc[ix]
                ap,buyers=score(y,variants[name].loc[ix])
                lo,hi=compare_predictions(y,control.loc[ix],variants[name].loc[ix],repetitions=800)
                rows.append(dict(month=m,split=split,variant=name,chosen=name==winner,ap20=ap,buyers=buyers,
                                 delta=ap-score(y,control.loc[ix])[0],ci_low=lo,ci_high=hi))
    report=pd.DataFrame(rows)
    report.to_csv(RESULTS/'february_uncertain_trees.csv',index=False)
    print(report.to_string(index=False))


if __name__=='__main__':
    run()
