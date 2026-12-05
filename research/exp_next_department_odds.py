"""Learn the next department from earlier shoppers' histories and integrate its possible return dates."""
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import softmax, logsumexp

from research.exp_department_exception import evaluate_increment, record_scores, supported_prediction
from research.exp_phrase_gate import load_cohorts
from research.exp_unseen_transitions import states
from sklearn.model_selection import KFold


def prefixes(c):
    b = states(c).sort_values(['customer_id', 'age', 'order_id'], ascending=[True, False, True])
    b['code'] = pd.Categorical(b.department).codes
    b['step'] = b.groupby('customer_id').cumcount()
    b['next'] = b.groupby('customer_id').code.shift(-1)
    ids = c.index
    nr, nc = len(ids), b.code.nunique()
    cnt = np.zeros((nr, nc), dtype=np.int16)
    trans = np.zeros((nr, nc, nc), dtype=np.int16)
    last_age = np.full((nr, nc), np.nan)
    last_gap = last_age.copy()
    last_type = np.zeros(nr, dtype=int)
    live_x = np.zeros((nr, nc, 7), dtype=np.float32)
    train_x, train_y, train_users = [], [], []
    grid = np.arange(nc)
    for step, events in b.groupby('step', sort=True):
        users = ids.get_indexer(events.customer_id)
        code = events.code.to_numpy()
        age = events.age.to_numpy()
        cnt[users, code] += 1
        if step:
            trans[users, last_type[users], code] += 1
        last_gap[users, code] = last_age[users, code] - age
        last_age[users, code] = age
        elapsed = last_age[users] - age[:, None]
        repeats = trans[users, code]
        design = np.stack([np.broadcast_to(grid, elapsed.shape) == code[:, None], np.log1p(cnt[users]),
                           np.log1p(repeats), np.exp(-np.nan_to_num(elapsed, nan=5000) / 90),
                           cnt[users] == 0, np.log1p(repeats) / np.sqrt(step + 1),
                           cnt[users] / (step + 1)], axis=2).astype('float32')
        observed = events.next.notna().to_numpy()
        # One deterministic subsample across steps reduces overrepresentation of very long histories.
        select = observed & ((step < 12) | (step % 4 == 0))
        train_x.append(design[select])
        train_y.append(events.next.to_numpy()[select].astype(int))
        train_users.append(users[select])
        live_x[users[~observed]] = design[~observed]
        last_type[users] = code
    b['gap'] = -b.groupby('customer_id').age.diff()
    personal = b.groupby('customer_id').gap.median().reindex(ids).to_numpy()
    recency = b.groupby('customer_id').age.min().reindex(ids).to_numpy()
    return (np.concatenate(train_x), np.concatenate(train_y), np.concatenate(train_users),
            live_x, cnt, last_age, last_gap, recency, personal)


def forecast(x, y, owners, train, query, live):
    sel = np.isin(owners, train)
    xx, yy = x[sel].astype(float), y[sel]
    n, categories, width = xx.shape
    def objective(beta):
        z = xx @ beta[:width] + beta[width:]
        p = softmax(z, axis=1)
        loss = (logsumexp(z, axis=1) - z[np.arange(n), yy]).sum()
        p[np.arange(n), yy] -= 1
        grad = np.r_[np.einsum('nk,nkd->d', p, xx), p.sum(axis=0)]
        return loss / n + .001 * (beta @ beta), grad / n + .002 * beta
    fit = minimize(objective, np.zeros(width + categories), jac=True, method='L-BFGS-B',
                   options={'maxiter': 90})
    if not fit.success:
        raise RuntimeError(fit.message)
    return softmax(live[query] @ fit.x[:width] + fit.x[width:], axis=1)


def clock_inputs(c):
    x, y, owners, live, count, age, interval, recent, typical = prefixes(c)
    month = c.scoring_date.dt.month.to_numpy()
    jan = np.flatnonzero(month == 1)
    splits = [(jan[a], jan[b]) for a, b in KFold(3, shuffle=True, random_state=883).split(jan)]
    splits.extend((np.flatnonzero(month < m), np.flatnonzero(month == m)) for m in (2, 3, 4))
    weights = np.zeros_like(age)
    for train, query in splits:
        weights[query] = forecast(x, y, owners, train, query, live)
    assert np.allclose(weights.sum(axis=1), 1)
    horizon = (c.scoring_date + pd.DateOffset(months=3) - c.scoring_date).dt.days.to_numpy()[:, None]
    empirical = count / count.sum(axis=1, keepdims=True)
    signals = {}
    for key, due in [('personal', typical[:, None] - age), ('department', interval - age),
                     ('wait', interval - recent[:, None])]:
        phase = due / horizon
        for label, mass in [('centre', np.exp(-.5 * ((phase - .5) / .24) ** 2)),
                            ('edge', np.exp(-.5 * (np.minimum(abs(phase), abs(1 - phase)) / .1) ** 2))]:
            val = np.nan_to_num(mass)
            signals[key + label] = (weights * val).sum(axis=1)
            signals[key + label + '_contrast'] = ((weights - empirical) * val).sum(axis=1)
    signals['unseen_probability'] = (weights * (count == 0)).sum(axis=1)
    signals['confidence'] = weights.max(axis=1)
    frame = pd.DataFrame(signals, index=c.index)
    valid = (count.sum(axis=1) >= 4) & ((count > 0).sum(axis=1) >= 2)
    return c.index[valid], frame


def run():
    c = load_cohorts()
    jan, record = record_scores(c)
    ids, x = clock_inputs(c)
    def recipe(block):
        return lambda history, ref: supported_prediction(c, history, ref, ids, block, direction='signed')
    variants = {'next_type': recipe(x), 'contrast': recipe(x.filter(like='_contrast'))}
    evaluate_increment(c, jan, record, variants, 'next_department_odds')


if __name__ == '__main__':
    run()
