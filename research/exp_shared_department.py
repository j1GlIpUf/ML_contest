"""Recalibrate the personal clock for mixed baskets with a persistent common department."""
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.linear_model import Ridge

from research.exp_family_revisits import benchmark, evaluate
from research.exp_personal_gap_states import ROOT, OOF
from research.exp_phrase_gate import load_cohorts


def profile(c):
    raw = pd.read_parquet(ROOT / 'orders.parquet', columns=['customer_id', 'order_id', 'order_date', 'product_id'])
    raw['age'] = (raw.customer_id.map(c.scoring_date) - pd.to_datetime(raw.order_date)).dt.days
    raw = raw[raw.age >= 14].merge(pd.read_parquet(ROOT / 'products.parquet', columns=['product_id', 'category']),
                                   on='product_id', validate='many_to_one')
    counts = raw.groupby(['customer_id', 'age', 'order_id', 'category']).size().unstack(fill_value=0)
    by = 'customer_id'
    present = counts.gt(0)
    tied = counts.eq(counts.max(axis=1), axis=0)
    mode = counts.idxmax(axis=1)
    groups = counts.reset_index()[[by, 'age']].groupby(by)
    n = groups.size()
    age = groups.age.min()
    gap = groups.age.diff().groupby(counts.index.get_level_values(by)).median()
    date = c.scoring_date.loc[n.index]
    horizon = (date + pd.DateOffset(months=3) - date).dt.days
    due = (gap - age) * 90 / horizon
    eligible = (n >= 4) & (present.groupby(level=by).any().sum(axis=1) > 1)
    masks = {
        'dominant': eligible & mode.groupby(level=by).nunique().eq(1),
        'tied': eligible & tied.groupby(level=by).all().any(axis=1),
        'present': eligible & present.groupby(level=by).all().any(axis=1)
    }
    # Smooth kernels for centre, both edges and adjacent days outside the interval.
    centers = np.array([-45, -12, 0, 15, 45, 75, 90, 102, 135])
    widths = np.array([25, 10, 8, 10, 18, 10, 8, 10, 25])
    kernel = np.exp(-.5 * ((due.to_numpy()[:, None] - centers) / widths) ** 2)
    return masks, pd.DataFrame(kernel, index=n.index).fillna(0)


def run():
    c = load_cohorts()
    gates, controls = benchmark(c)
    jan = pd.concat([pd.read_parquet(OOF / f'january_fold_{i}.parquet').quarters for i in range(5)])
    baseline = pd.concat([jan, controls[2], controls[3]])
    masks, x = profile(c)
    def recipe(mask):
        members = mask.index[mask]
        def predict(past, ref, gate):
            fit, hold = past.index.intersection(members), ref.index.intersection(members)
            p = baseline.loc[fit].clip(.001, .999)
            variance = (p * (1 - p)).clip(lower=.035)
            model = Ridge(alpha=5, fit_intercept=False).fit(x.loc[fit], (c.target.loc[fit] - p) / variance,
                                                            sample_weight=variance)
            pred = ref.copy()
            pred.loc[hold] = expit(logit(ref.loc[hold].clip(.001, .999)) + .65 * model.predict(x.loc[hold]))
            return pred
        return predict
    evaluate(c, {name: recipe(mask) for name, mask in masks.items()}, 'shared_department', gates, controls, export_trial=True)


if __name__ == '__main__':
    run()
