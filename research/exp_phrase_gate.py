"""Evaluate repeated department sequences as a correction to the public champion."""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from research.exp_ambiguous_baskets import forecasts
from research.exp_lambda_ap import current_score
from research.exp_personal_gap_states import ROOT, OOF, RESULTS, score
from research.exp_tempo_replay import features, rerank
from research.paired_validation import compare_predictions, public_sized_comparison


def phrase_features(age, counts, horizon):
    state = counts.argmax(axis=1)
    dominant = forecasts(age,state[None,:],horizon)[0]
    history = tuple(state[::-1])
    tokens = [(v,) for v in history]
    phrases = []
    # Replace a repeated adjacent pair by a single token, keeping the full
    # department sequence. Overlapping repeats must support two disjoint uses.
    while len(tokens)>2:
        pairs = Counter(zip(tokens,tokens[1:]))
        for (left,right),count in pairs.most_common():
            if count<2:
                break
            merged = []
            occurrences = 0
            j = 0
            while j<len(tokens):
                if j+1<len(tokens) and tokens[j]==left and tokens[j+1]==right:
                    merged.append(left+right)
                    occurrences+=1
                    j+=2
                else:
                    merged.append(tokens[j])
                    j+=1
            if occurrences>=2:
                tokens = merged
                phrases.append(left+right)
                break
        else:
            break
        if count<2:
            break
    days = -age[::-1]
    future, weights, lengths = [],[],[]
    for phrase in phrases:
        size = len(phrase)
        starts = [i for i in range(len(history)-size+1) if history[i:i+size]==phrase]
        for matched in range(1,size):
            if history[-matched:]!=phrase[:matched]:
                continue
            for i in starts:
                anchor = i+matched-1
                wait = days[anchor+1]-days[anchor]
                future.append(wait-age[0])
                weights.append(matched*matched/len(starts))
                lengths.append(matched)
    vals = [len(phrases),1-len(tokens)/len(history),len(tokens[-1]),max(map(len,phrases),default=0)]
    if weights:
        w = np.array(weights)
        dates = np.array(future)
        mass = np.exp(-.5*((dates-horizon/2)/22)**2)
        for mask in (np.ones(len(w),dtype=bool),np.array(lengths)==max(lengths)):
            v = w[mask]
            vals.extend([np.log1p(v.sum()),v@mass[mask]/(1+v.sum()),
                         v@((dates[mask]>=0)&(dates[mask]<horizon))/(1+v.sum())])
    else:
        vals.extend([0.]*6)
    return np.r_[dominant,vals]


def load_cohorts():
    c = pd.concat([pd.read_csv(ROOT/f,parse_dates=['scoring_date']) for f in ('train.csv','test.csv')]).set_index('customer_id')
    return c


def evaluate(c,blocks,experiment,gate_dir=None):
    month = c.scoring_date.dt.month
    jan = [pd.read_parquet(OOF/f'january_fold_{i}.parquet').quarters for i in range(5)]
    past = pd.concat(jan)
    rows = []
    for m in (2,3,4):
        hold, train = c.index[month==m], c.index[month<m]
        if m==4:
            if not promoted:
                break
            ref = pd.read_csv(RESULTS/'stability_gate_kaggle.csv').set_index('customer_id').score.loc[hold]
        elif gate_dir is not None:
            ref = pd.read_parquet(gate_dir/f'gate_{m}.parquet').score.loc[hold]
        elif (OOF/f'stability_gate_{m}.parquet').exists():
            ref = pd.read_parquet(OOF/f'stability_gate_{m}.parquet').score.loc[hold]
        else:
            ref = current_score(c,m,train,hold)
        assert ref.between(0,1).all() and set(past.index)==set(train)
        for name,block in blocks.items():
            if m==4 and name!=winner:
                continue
            p = rerank(block,c.target,train,past,ref)
            if m==4:
                sample = pd.read_csv(ROOT/'sample_submission.csv')
                sample['score'] = sample.customer_id.map(p)
                assert sample.columns.tolist()==['customer_id','score'] and len(sample)==25000
                assert sample.customer_id.is_unique and set(sample.customer_id)==set(hold) and sample.score.between(0,1).all()
                sample.to_csv(RESULTS/f'{experiment}_kaggle.csv',index=False)
                break
            y = c.target.loc[hold]
            ap,buyers = score(y,p)
            reference,ref_buyers = score(y,ref)
            lo,hi = compare_predictions(y,ref,p,repetitions=1000)
            sim = public_sized_comparison(y,ref,p,repetitions=1000)
            rows.append(dict(month=m,variant=name,ap20=ap,buyers=buyers,gate_ap=reference,
                             gate_buyers=ref_buyers,delta_vs_gate=ap-reference,ci_low=lo,ci_high=hi,
                             subset_win_rate=sim['fraction_improved']))
        past = pd.concat([past,ref])
        if m==2:
            winner = max(rows,key=lambda r:r['ap20'])['variant']
        if m==3:
            promoted = all(r['delta_vs_gate']>0 for r in rows if r['variant']==winner)
    report = pd.DataFrame(rows)
    report.to_csv(RESULTS/f'{experiment}.csv',index=False)
    print(report.to_string(index=False))


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--gate-dir',type=Path,help='Optional cached gate_2.parquet and gate_3.parquet with a score column')
    gate_dir = parser.parse_args().gate_dir
    c = load_cohorts()
    x = features(c,phrase_features)
    evaluate(c,{'dominant':x.iloc[:,:11],'phrases':x},'phrase_gate',gate_dir)
