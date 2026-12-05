"""Transfer held-out forecast errors from customers with similar six-receipt sequences."""
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.special import expit, logit
from research.exp_checkout_transfer import covariates, transport, weighted_ap
from research.exp_department_exception import receipts_by_category, record_scores
from research.exp_personal_gap_states import RESULTS, ROOT, score
from research.exp_phrase_gate import load_cohorts
from research.paired_validation import compare_predictions, public_sized_comparison


def trial(c, make_predictions, experiment, reference=record_scores):
    history, record = reference(c)
    domain = covariates(c)
    rows = []
    for month in (2, 3, 4):
        ref = record[month]
        variants = make_predictions(history, ref)
        if month == 4:
            if promote:
                pred = variants[winner]
                sample = pd.read_csv(ROOT / 'sample_submission.csv')
                assert sample.customer_id.is_unique and set(sample.customer_id) == set(pred.index)
                sample['score'] = sample.customer_id.map(pred)
                assert len(sample) == 25000 and sample.score.between(0, 1).all()
                sample.to_csv(RESULTS / f'{experiment}_kaggle.csv', index=False)
            break
        w, auc = transport(domain.loc[ref.index], domain.loc[record[4].index])
        y = c.target.loc[ref.index]
        base_ap = score(y, ref)[0]
        base_weighted = weighted_ap(y, ref, w)
        for name, pred in variants.items():
            assert pred.index.equals(ref.index) and pred.between(0, 1).all()
            ap, buyers = score(y, pred)
            lo, hi = compare_predictions(y, ref, pred, repetitions=800)
            subs = public_sized_comparison(y, ref, pred, repetitions=1000)
            rows.append(dict(month=month, variant=name, ap20=ap, buyers=buyers, delta=ap-base_ap,
                             adjusted_delta=weighted_ap(y, pred, w)-base_weighted, auc=auc,
                             ci_low=lo, ci_high=hi, subset_win=subs['fraction_improved']))
        if month == 2:
            winner = max(rows, key=lambda r: r['delta'])['variant']
        if month == 3:
            promote = all(min(r['delta'], r['adjusted_delta']) > 0 for r in rows if r['variant'] == winner)
        history = pd.concat([history, ref])
    report = pd.DataFrame(rows)
    report['feb_choice'] = report.variant.eq(winner)
    report.to_csv(RESULTS / f'{experiment}.csv', index=False)
    print(report.round(6).to_string(index=False), flush=True)


def sequences(c, depth):
    raw = receipts_by_category(c)
    keys = ['customer_id', 'age', 'order_id']
    counts = raw.groupby(keys + ['category']).size().unstack(fill_value=0)
    b = counts.idxmax(axis=1).rename('cat').reset_index().sort_values(keys)
    b['state'] = pd.Categorical(b.cat).codes
    b['items'] = counts.sum(axis=1).to_numpy()
    g = b.groupby('customer_id', sort=False)
    n = g.size().loc[c.index]
    gap = g.age.diff().groupby(b.customer_id).median().reindex(c.index)
    recency = g.age.first().reindex(c.index)
    diversity = g.state.nunique().reindex(c.index)
    span = g.age.max().reindex(c.index) - recency
    phase = (gap - recency - 45) / 25
    pre = np.column_stack([np.log(n), np.log1p(recency), np.arcsinh(phase.fillna(0)),
                           np.log1p(span) / 2, np.log(diversity)])
    b['rank'] = g.cumcount()
    last = b[b['rank'] < depth]
    def matrix(col, fill):
        return last.pivot(index='customer_id', columns='rank', values=col).reindex(c.index).fillna(fill).to_numpy()
    dates = matrix('age', -1)
    times = np.log1p(np.maximum(dates - dates[:, :1], 0) / 12)
    return n, pre, times, matrix('state', -1), np.log1p(matrix('items', 0))


def align(query, neighbours, time, state, volume):
    # Minimum edit cost. Omitting an older receipt allows asynchronous histories
    # to match again after a one-off visit to another department.
    depth = time.shape[1]
    shape = neighbours.shape
    last = [np.zeros(shape, dtype='float32')]
    for j in range(depth):
        last.append(last[-1] + .9 * (state[neighbours, j] >= 0))
    for i in range(depth):
        q = query[:, None]
        valid = state[q, i] >= 0
        row = [last[0] + .9 * valid]
        for j in range(depth):
            active = state[neighbours, j] >= 0
            cost = (.55 * np.abs(time[q, i] - time[neighbours, j])
                    + .85 * (state[q, i] != state[neighbours, j])
                    + .2 * np.abs(volume[q, i] - volume[neighbours, j]))
            sub = np.where(valid & active, cost, .9 * (valid != active))
            row.append(np.minimum(np.minimum(last[j + 1] + .9 * valid, row[-1] + .9 * active), last[j] + sub))
        last = row
    return last[-1]


def run():
    c = load_cohorts()
    n, pre, time, state, volume = sequences(c, 6)
    def predict(history, ref):
        fit = c.index.get_indexer(history.index[n.loc[history.index] >= 4])
        query = c.index.get_indexer(ref.index[n.loc[ref.index] >= 4])
        prior = pd.concat([history, ref]).reindex(c.index).to_numpy()
        space = np.column_stack([pre, 1.4 * logit(np.clip(prior, .015, .985))])
        tree = cKDTree(space[fit])
        methods = {name: ref.copy() for name in ('coarse', 'aligned')}
        residual = c.target.to_numpy() - prior
        for start in range(0, len(query), 300):
            q = query[start:start+300]
            distance, candidates = tree.query(space[q], k=120, workers=4)
            neighbours = fit[candidates]
            cost = align(q, neighbours, time, state, volume)
            for name, metric in [('coarse', distance), ('aligned', distance + cost / 4)]:
                w = np.exp(-2 * metric)
                denom = (w * (prior[neighbours] * (1 - prior[neighbours]))).sum(axis=1) + 10
                shift = (w * residual[neighbours]).sum(axis=1) / denom
                methods[name].loc[c.index[q]] = expit(logit(prior[q].clip(.001, .999)) + .6*shift)
        return methods
    trial(c, predict, 'elastic_histories')


if __name__ == '__main__':
    run()
