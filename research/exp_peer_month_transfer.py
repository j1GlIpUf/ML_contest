"""Hold the March cohort fixed while changing which earlier month supplies the neighbours."""
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.spatial import cKDTree
from research.exp_checkout_transfer import covariates, transport, weighted_ap
from research.exp_department_exception import record_scores
from research.exp_personal_gap_states import RESULTS, score
from research.exp_personal_percentile_peers import space
from research.exp_phrase_gate import load_cohorts
from research.paired_validation import public_sized_comparison


def run():
    c = load_cohorts()
    n, z, _ = space(c)
    jan, record = record_scores(c)
    dom = covariates(c)
    ref = record[3]
    hold = c.index.get_indexer(ref.index[n.loc[ref.index] >= 4])
    weights, _ = transport(dom.loc[ref.index], dom.loc[record[4].index])
    p = pd.concat([jan, record[2], ref]).reindex(c.index).to_numpy()
    design = np.column_stack([z, 1.4*logit(p.clip(.015, .985))])
    residual = c.target.to_numpy()-p
    y = c.target.loc[ref.index]
    rows = []
    for name, hist in [('January', jan), ('February', record[2]), ('combined', pd.concat([jan, record[2]]))]:
        f = c.index.get_indexer(hist.index[n.loc[hist.index] >= 4])
        dist, indices = cKDTree(design[f]).query(design[hold], k=120, workers=4)
        near = f[indices]
        w = np.exp(-2*dist)
        info = (w*p[near]*(1-p[near])).sum(axis=1) + 10
        delta = (w*residual[near]).sum(axis=1)/info
        pred = ref.copy()
        pred.loc[c.index[hold]] = expit(logit(p[hold].clip(.001, .999))+.6*delta)
        ap, k = score(y, pred)
        stats = public_sized_comparison(y, ref, pred, repetitions=1600, seed=706)
        rows.append(dict(training=name, ap20=ap, buyers=k, delta=ap-score(y,ref)[0],
                         weighted_delta=weighted_ap(y,pred,weights)-weighted_ap(y,ref,weights),
                         subset_win=stats['fraction_improved'], subset_p025=stats['delta_p025'],
                         subset_p975=stats['delta_p975']))
    df = pd.DataFrame(rows)
    expected = pd.read_csv(RESULTS / 'elastic_histories.csv').query("month == 3 and variant == 'coarse'").iloc[0]
    assert abs(expected.ap20-df.iloc[-1].ap20)<1e-12
    df.to_csv(RESULTS / 'peer_month_transfer.csv', index=False)
    print(df.round(6).to_string(index=False))


if __name__ == '__main__':
    run()
