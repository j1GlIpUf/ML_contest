"""Forecast a shopper's next purchase after separating one off-department receipt."""
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

from research.exp_family_revisits import benchmark
from research.exp_personal_gap_states import ROOT, OOF, RESULTS, score
from research.exp_phrase_gate import load_cohorts
from research.exp_shared_department import profile
from research.paired_validation import compare_predictions, public_sized_comparison


def supported_prediction(c, history, ref, members, x, weight=.65, direction="raise"):
    fit, hold = history.index.intersection(members), ref.index.intersection(members)
    if len(hold) == 0:
        return ref.copy()
    def estimate(ids):
        p = history.loc[ids].clip(.001, .999)
        variance = (p * (1 - p)).clip(lower=.035)
        mdl = Ridge(alpha=5 * len(ids) / len(fit), fit_intercept=False)
        mdl.fit(x.loc[ids], (c.target.loc[ids] - p) / variance, sample_weight=variance)
        return mdl.predict(x.loc[hold])
    full = estimate(fit)
    partitions = KFold(8, shuffle=True, random_state=772)
    copies = np.stack([estimate(fit[a]) for a, _ in partitions.split(fit)])
    error = np.sqrt(7 * copies.var(axis=0))
    if direction == "signed":
        shift = np.sign(full) * np.maximum(0, np.abs(full) - error)
    else:
        shift = np.maximum(0, full - error)
    pred = ref.copy()
    pred.loc[hold] = expit(logit(ref.loc[hold].clip(.001, .999)) + weight * shift)
    return pred


def record_scores(c, *, include_original=False):
    gates, old = benchmark(c)
    jan = pd.concat([pd.read_parquet(OOF / f'january_fold_{i}.parquet').quarters for i in range(5)])
    baseline = pd.concat([jan, old[2], old[3]])
    masks, x = profile(c)
    group = x.index[masks['dominant']]
    prior_ids = jan.index
    record = {}
    for month in (2, 3, 4):
        record[month] = supported_prediction(c, baseline.loc[prior_ids], old[month], group, x)
        prior_ids = prior_ids.append(gates[month].index)
    report = pd.read_csv(RESULTS / 'supported_department.csv').query("variant == 'supported_uplift'").set_index('month')
    for month in (2, 3):
        ap, buyers = score(c.target.loc[record[month].index], record[month])
        assert abs(ap - report.loc[month, 'ap20']) < 1e-12 and buyers == report.loc[month, 'buyers']
    official = pd.read_csv(RESULTS / 'supported_department_kaggle.csv').set_index('customer_id').score
    np.testing.assert_allclose(record[4].loc[official.index], official, rtol=0, atol=1e-14)
    if include_original:
        return jan, record, old
    return jan, record


def clock_basis(c, receipts):
    group = receipts.groupby('customer_id').age
    recency = group.min()
    gap = group.diff().groupby(receipts.customer_id).median()
    date = c.scoring_date.loc[recency.index]
    horizon = (date + pd.DateOffset(months=3) - date).dt.days
    due = (gap - recency) * 90 / horizon
    centers = np.array([-45, -12, 0, 15, 45, 75, 90, 102, 135])
    widths = np.array([25, 10, 8, 10, 18, 10, 8, 10, 25])
    values = np.exp(-.5 * ((due.to_numpy()[:, None] - centers) / widths) ** 2)
    return pd.DataFrame(values, index=recency.index).fillna(0)


def receipts_by_category(c):
    raw = pd.read_parquet(ROOT / 'orders.parquet')
    raw['age'] = (raw.customer_id.map(c.scoring_date) - pd.to_datetime(raw.order_date)).dt.days
    return raw[raw.age >= 14].merge(pd.read_parquet(ROOT / 'products.parquet'), on='product_id', validate='many_to_one')


def exception_features(c):
    keys = ['customer_id', 'age', 'order_id']
    raw = receipts_by_category(c)
    counts = raw.groupby(keys + ['category']).size().unstack(fill_value=0)
    b = counts.idxmax(axis=1).rename('department').reset_index()
    frequencies = b.groupby(['customer_id', 'department']).size().rename('n').reset_index()
    favourite = frequencies.sort_values(['n', 'department'], ascending=[False, True]).drop_duplicates('customer_id').set_index('customer_id')
    size = b.groupby('customer_id').size()
    ids = size.index[(size >= 4) & size.sub(favourite.n).eq(1)]
    b = b[b.customer_id.isin(ids)].copy()
    keep = b.department.eq(b.customer_id.map(favourite.department))
    discordant = b[~keep]
    item_counts = counts.loc[pd.MultiIndex.from_frame(discordant[keys])].to_numpy()
    cols = counts.columns.get_indexer(discordant.customer_id.map(favourite.department))
    contains = item_counts[np.arange(len(cols)), cols] > 0
    all_orders = clock_basis(c, b)
    usual = clock_basis(c, b[keep])
    assert len(discordant) == len(ids) and all_orders.index.equals(usual.index)
    return {'all_receipts': (ids, all_orders), 'usual_receipts': (ids, usual),
            'mixed_exception': (pd.Index(discordant.loc[contains, 'customer_id']), usual)}


def evaluate_increment(c, jan, record, variants, name):
    history = jan
    rows = []
    for month in (2, 3, 4):
        ref = record[month]
        for variant, predict in variants.items():
            if month == 4 and variant != winner:
                continue
            pred = predict(history, ref)
            assert pred.index.equals(ref.index) and pred.between(0, 1).all()
            if month == 4:
                sample = pd.read_csv(ROOT / 'sample_submission.csv')
                assert len(sample) == 25000 and sample.customer_id.is_unique and set(sample.customer_id) == set(pred.index)
                sample['score'] = sample.customer_id.map(pred)
                sample.to_csv(RESULTS / f'{name}_kaggle.csv', index=False)
                break
            labels = c.target.loc[ref.index]
            ap, buyers = score(labels, pred)
            lo, hi = compare_predictions(labels, ref, pred, repetitions=800)
            sim = public_sized_comparison(labels, ref, pred, repetitions=800)
            rows.append(dict(month=month, variant=variant, ap20=ap, buyers=buyers, delta=ap-score(labels, ref)[0],
                             ci_low=lo, ci_high=hi, subset_win=sim['fraction_improved'], control_public=.77719))
        if month == 2:
            winner = max(rows, key=lambda row: row['ap20'])['variant']
        history = pd.concat([history, ref])
    result = pd.DataFrame(rows)
    result['chosen_feb'] = result.variant.eq(winner)
    result.to_csv(RESULTS / f'{name}.csv', index=False)
    print(result.to_string(index=False), flush=True)


def run():
    c = load_cohorts()
    jan, record = record_scores(c)
    def recipe(members, x):
        return lambda history, ref: supported_prediction(c, history, ref, members, x)
    variants = {name: recipe(ids, x) for name, (ids, x) in exception_features(c).items()}
    evaluate_increment(c, jan, record, variants, 'department_exception')


if __name__ == '__main__':
    run()
