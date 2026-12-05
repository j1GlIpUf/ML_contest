"""Estimate an individual's seasonal lift using exposure-matched adjacent windows."""
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from research.exp_family_revisits import benchmark, evaluate
from research.exp_personal_gap_states import ROOT, OOF
from research.exp_phrase_gate import load_cohorts


def seasonal_features(c):
    raw = pd.read_parquet(ROOT / 'orders.parquet', columns=['customer_id', 'order_date']).drop_duplicates()
    raw['age'] = (raw.customer_id.map(c.scoring_date) - pd.to_datetime(raw.order_date)).dt.days
    raw = raw[raw.age >= 14]
    row = c.index.get_indexer(raw.customer_id)
    age = raw.age.to_numpy()
    first = raw.groupby('customer_id').age.max().reindex(c.index).to_numpy()
    # The first purchase defines entry into observation. Exclude its event and day.
    observed = age < first[row]
    row, age = row[observed], age[observed]
    count = np.bincount(row, minlength=len(c))
    rate = (count + 1) / (np.maximum(first - 14, 0) + 60)
    views = {}
    years = []
    end = c.scoring_date + pd.DateOffset(months=3)
    for lag in (1, 2):
        recent = (c.scoring_date - (end - pd.DateOffset(years=lag))).dt.days.to_numpy() + 1
        length = ((end - pd.DateOffset(years=lag)) - (c.scoring_date - pd.DateOffset(years=lag))).dt.days.to_numpy()
        def window(offset):
            lower = recent + length * offset
            upper = lower + length
            events = np.bincount(row, weights=(age >= lower[row]) & (age < upper[row]), minlength=len(c))
            exposure = (np.minimum(upper, first) - np.maximum(14, lower)).clip(0)
            return events, exposure
        target, exposure = window(0)
        left, left_days = window(-1)
        right, right_days = window(1)
        adjacent = left + right
        adjacent_days = left_days + right_days
        # Posterior rate ratio shrinks to one with little within-person exposure.
        reference_rate = (adjacent + 90 * rate) / (adjacent_days + 90)
        lift = np.log((target + 2) / (exposure * reference_rate + 2))
        years.append(lift)
        views[f'lift_{lag}'] = lift
        views[f'return_{lag}'] = (target > 0) - (1 - np.exp(-reference_rate * exposure))
        views[f'excess_{lag}'] = (target - reference_rate * exposure) / np.sqrt(2 + reference_rate * exposure)
    views['agreement'] = np.sign(years[0]) * np.minimum(abs(years[0]), abs(years[1])) * (years[0] * years[1] > 0)
    return pd.DataFrame(views, index=c.index), pd.Series(count + 1, index=c.index)


def run():
    c = load_cohorts()
    gates, controls = benchmark(c)
    jan = pd.concat([pd.read_parquet(OOF / f'january_fold_{i}.parquet').quarters for i in range(5)])
    baseline = pd.concat([jan, controls[2], controls[3]])
    features, days = seasonal_features(c)

    def recipe(minimum_days, first_year_only=False):
        frame = features.filter(regex='_1$') if first_year_only else features
        def predict(past, ref, gate):
            fit = past.index[days.loc[past.index] >= minimum_days]
            hold = ref.index[days.loc[ref.index] >= minimum_days]
            p = baseline.loc[fit].clip(.001, .999)
            scale = StandardScaler().fit(frame.loc[fit])
            x = np.clip(scale.transform(frame.loc[fit]), -4, 4)
            variance = (p * (1 - p)).clip(lower=.035)
            model = Ridge(alpha=100, fit_intercept=False).fit(x, (c.target.loc[fit] - p) / variance,
                         sample_weight=variance * (.3 + .7 * expit((p - .55) * 12)))
            delta = model.predict(np.clip(scale.transform(frame.loc[hold]), -4, 4))
            pred = ref.copy()
            pred.loc[hold] = expit(logit(ref.loc[hold].clip(.001, .999)) + .5 * delta)
            return pred
        return predict

    variants = {'last_year': recipe(4, True), 'two_years': recipe(4), 'frequent': recipe(12)}
    evaluate(c, variants, 'personal_seasons', gates, controls)


if __name__ == '__main__':
    run()
