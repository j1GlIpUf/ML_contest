"""Conservatively substitute a consensus of temporally trained boosting models."""
import numpy as np
import pandas as pd
from scipy.special import expit,logit
from research.exp_family_revisits import benchmark
from research.exp_personal_gap_states import ROOT,OOF,RESULTS,score
from research.exp_phrase_gate import load_cohorts
from research.paired_validation import compare_predictions


def candidates(ref,m):
    scores=pd.read_parquet(OOF/f'tail_predictions_{m}.parquet').loc[ref.index].clip(.002,.998)
    primary=logit(scores.lightgbm_plain)
    # Require agreement between independently fitted tree families. If the
    # alternatives straddle LightGBM, there is no directional correction.
    xgb=logit(scores.xgboost_plain)-primary
    cat=logit(scores.catboost_plain)-primary
    agree=np.sign(cat)*np.minimum(abs(xgb),abs(cat))*(np.sign(cat)==np.sign(xgb))
    other=(logit(scores.xgboost_weighted)+logit(scores.catboost_weighted))/2-primary
    centered=logit(ref.clip(.001,.999))
    return {'baseline':ref,'consensus':expit(centered+.15*agree.clip(-1,1)),
            'weighted':expit(centered+.12*other.clip(-1,1)),
            'consensus_and_weighted':expit(centered+.10*(agree+other).clip(-1.5,1.5))}


def run():
    c=load_cohorts()
    _,controls=benchmark(c)
    rows=[]
    for m in (2,3,4):
        ref=controls[m]
        rank=candidates(ref,m)
        if m==2:
            shuffled=np.random.default_rng(8091).permutation(ref.index)
            discovery,check=shuffled[:15000],shuffled[15000:]
            winner=max(rank,key=lambda name:score(c.target.loc[discovery],rank[name].loc[discovery])[0])
            slices={'selection':discovery,'check':check,'full':ref.index}
        elif m==3:
            slices={'full':ref.index}
        else:
            if winner!='baseline':
                s=pd.read_csv(ROOT/'sample_submission.csv')
                s['score']=s.customer_id.map(rank[winner])
                assert len(s)==25000 and s.customer_id.is_unique and set(s.customer_id)==set(ref.index) and s.score.between(0,1).all()
                s.to_csv(RESULTS/'february_consensus_kaggle.csv',index=False)
            break
        for split,ix in slices.items():
            for name in (rank if split=='selection' else dict.fromkeys(['baseline',winner])):
                y=c.target.loc[ix]
                ap,buyers=score(y,rank[name].loc[ix])
                lo,hi=compare_predictions(y,ref.loc[ix],rank[name].loc[ix],repetitions=800)
                rows.append(dict(month=m,split=split,variant=name,chosen=name==winner,ap20=ap,buyers=buyers,
                                 delta=ap-score(y,ref.loc[ix])[0],ci_low=lo,ci_high=hi))
    report=pd.DataFrame(rows)
    report.to_csv(RESULTS/'february_consensus.csv',index=False)
    print(report[report.chosen].to_string(index=False))


if __name__=='__main__':
    run()
