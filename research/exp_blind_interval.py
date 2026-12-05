"""Learn whether a purchase hidden by the reporting lag is followed by a quarterly return."""
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.model_selection import KFold

from research.exp_family_revisits import benchmark, evaluate
from research.exp_personal_gap_states import ROOT, OOF
from research.exp_phrase_gate import load_cohorts
from research.exp_price_lattice import calibrated


def snapshots(c):
    raw = pd.read_parquet(ROOT / 'orders.parquet').join(c.scoring_date, on='customer_id')
    raw['age'] = (raw.scoring_date - pd.to_datetime(raw.order_date)).dt.days
    daily = raw[raw.age >= 14].groupby(['customer_id', 'age']).agg(
        orders=('order_id', 'nunique'), units=('product_id', 'size'),
        spend=('paid_price', 'sum'), discount=('discount_percent', 'mean')).reset_index()
    def view(shift):
        date = c.scoring_date - pd.Timedelta(days=shift)
        horizon = (date + pd.DateOffset(months=3) - date).dt.days
        past = daily[daily.age >= shift + 14].copy()
        past['elapsed'] = past.age - shift
        g = past.groupby('customer_id', sort=False)
        past['gap'] = g.age.diff()
        x = g.agg(days=('age', 'size'), recency=('elapsed', 'min'), first=('elapsed', 'max'),
                  median_gap=('gap', 'median'), mean_gap=('gap', 'mean'), variability=('gap', 'std'),
                  units=('units', 'mean'), orders=('orders', 'sum'), price=('spend', 'mean'))
        x = x.join(g[['spend', 'units', 'discount']].first().add_prefix('last_'))
        x['last_gap'] = past.loc[g.cumcount() == 1].set_index('customer_id').gap
        x['due'] = x.median_gap - x.recency
        for width in (30, 90, 180):
            x[f'days_{width}'] = past.elapsed.lt(14 + width).groupby(past.customer_id).sum()
        if shift:
            # Positive ages 1..13 are hidden. The endpoint day at age 14 is visible.
            assert (shift - horizon + 1 >= 14).all()
            hidden = daily.age.between(shift + 1, shift + 13)
            future = daily.age.le(shift) & daily.age.gt(shift - daily.customer_id.map(horizon))
            outcome = 2 * hidden.groupby(daily.customer_id).any().astype(int) + future.groupby(daily.customer_id).any()
            return x.assign(outcome=outcome.loc[x.index].astype(int))
        return x
    # Spacing wider than a quarter limits repeated use of the same outcome days.
    history = pd.concat([view(offset) for offset in (110, 211, 312, 413, 514)])
    return history, view(0)


def conditional_features(history, live, fit_ids, hold_ids):
    train = history.loc[history.index.isin(fit_ids)]
    model = LGBMClassifier(n_estimators=100, num_leaves=15, min_child_samples=130,
                            learning_rate=.055, reg_lambda=12, n_jobs=4, verbosity=-1, random_state=208)
    cols = list(live.columns)
    model.fit(train[cols], train.outcome)
    assert np.array_equal(model.classes_, np.arange(4))
    no_no, no_yes, yes_no, yes_yes = model.predict_proba(live.loc[hold_ids, cols]).T
    hidden = yes_yes + yes_no
    after_hidden = yes_yes / hidden.clip(.0001)
    after_quiet = no_yes / (no_no + no_yes).clip(.0001)
    return pd.DataFrame({'quarter': no_yes + yes_yes, 'hidden': hidden, 'after_quiet': after_quiet,
                         'after_hidden': after_hidden, 'joint': yes_yes,
                         'increment': hidden * (after_hidden - after_quiet)}, index=hold_ids)


def run():
    c = load_cohorts()
    gates, controls = benchmark(c)
    jan = pd.concat([pd.read_parquet(OOF / f'january_fold_{i}.parquet').quarters for i in range(5)])
    baseline = pd.concat([jan, controls[2], controls[3]])
    hist, live = snapshots(c)
    ids = jan.index
    splits = [(ids[a], ids[b]) for a, b in KFold(4, shuffle=True, random_state=708).split(ids)]
    month = c.scoring_date.dt.month
    splits.extend((c.index[month < m], c.index[month == m]) for m in (2, 3, 4))
    x = pd.concat([conditional_features(hist, live, fit, hold) for fit, hold in splits], verify_integrity=True)
    assert set(x.index) == set(c.index) and np.isfinite(x.to_numpy()).all()
    variants = {'quarter_only': x[['quarter']], 'blind_path': x[['hidden', 'joint', 'increment']],
                'conditional': x}
    evaluate(c, {name: calibrated(block, c, baseline) for name, block in variants.items()},
             'blind_interval', gates, controls)


if __name__ == '__main__':
    run()
