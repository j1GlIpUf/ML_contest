"""Average the specialist ranking over sampling uncertainty in the shortlist boundary."""
import os
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.polynomial.hermite import hermgauss
from research.exp_department_extension import confirmation, specialist
from research.exp_department_precision_band import first_uncertain_rank
from research.exp_department_shrinkage import make_predictor
from research.exp_elastic_histories import trial
from research.exp_personal_gap_states import RESULTS, score
from research.exp_phrase_gate import load_cohorts
from research.exp_pure_department_donor import data


def order_band(ref, expert, lo, hi):
    ranked = ref.sort_values(ascending=False, kind='stable')
    band = ranked.iloc[round(len(ref)*lo):round(len(ref)*hi)]
    keys = expert.loc[band.index].sort_values(kind='stable').index
    pred = ref.copy()
    pred.loc[keys] = np.sort(band.to_numpy())
    return pred


def components(c):
    jan, old = confirmation(c)
    strength = make_predictor(c)
    pure,mixed,features,due = data(c)
    history = jan
    pieces = []
    for month in (2,3,4):
        adjusted = strength(history,old[month])['half']
        earlier = history.index.intersection(pure.append(mixed))
        expert = specialist(c,features,earlier,adjusted.index.intersection(pure),adjusted,due)
        start = first_uncertain_rank(c,history)
        champion = order_band(adjusted,expert,start,.20)
        pieces.append(pd.DataFrame(dict(strength=adjusted,expert=expert,champion=champion,start=start)))
        history = pd.concat([history,old[month]])
    return jan,pd.concat(pieces,verify_integrity=True)


def baseline(c):
    cache = os.getenv('LAMODA_PRECISION_CACHE')
    if cache and Path(cache).is_file():
        frame = pd.read_parquet(cache)
        jan = frame.champion.loc[c.scoring_date.loc[frame.index].dt.month==1].dropna()
        frame = frame.drop(index=jan.index)
    else:
        jan,frame = components(c)
        if cache:
            pd.concat([jan.rename('champion').to_frame(),frame],verify_integrity=True).to_parquet(cache)
    report = pd.read_csv(RESULTS/'department_precision_band.csv').query("variant=='combined'").set_index('month')
    submission = pd.read_csv(RESULTS/'department_precision_band_kaggle.csv').set_index('customer_id').score
    scores = {}
    for month in (2,3,4):
        ids = c.index[c.scoring_date.dt.month==month]
        ref = frame.champion.loc[ids]
        if month<4:
            ap, k = score(c.target.loc[ids],ref)
            assert abs(ap-report.loc[month,'ap20']) < 1e-12 and k==report.loc[month,'buyers']
        else:
            np.testing.assert_allclose(ref.loc[submission.index],submission,atol=1e-14,rtol=0)
        scores[month] = ref
    return jan,scores,frame


def run():
    c = load_cohorts()
    jan,record,frame = baseline(c)
    nodes,weights = hermgauss(15)
    def predict(history,ref):
        block = frame.loc[ref.index]
        results = {}
        # The public-sized simulations draw one fifth of each cohort.
        # Rank of the twentieth percentile in the full group has finite-population variance.
        std = np.sqrt(.2*.8*(1-.2)/(.2*len(ref)))
        for name,factor in [('sampling',1.),('wider',2.)]:
            mean = np.zeros(len(ref))
            for z,w in zip(nodes,weights):
                hi = .2 + np.sqrt(2.)*z*std*factor
                pred = order_band(block.strength,block.expert,block.start.iloc[0],hi)
                mean += (pred.to_numpy()-ref.to_numpy()) * w/np.sqrt(np.pi)
            results[name] = ref+mean
        return results
    trial(c,predict,'precision_buffer',reference=lambda _: (jan,record))


if __name__ == '__main__':
    run()
