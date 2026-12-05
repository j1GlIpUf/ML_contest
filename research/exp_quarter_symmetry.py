"""Pool opposite quarter edges to estimate a short-history purchase probability."""
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression

from research.exp_family_revisits import benchmark, evaluate
from research.exp_personal_gap_states import ROOT
from research.exp_phrase_gate import load_cohorts


def quarter_shape(c):
    raw = pd.read_parquet(ROOT / 'orders.parquet', columns=['customer_id', 'order_id', 'order_date', 'product_id'])
    raw['age'] = (raw.customer_id.map(c.scoring_date) - pd.to_datetime(raw.order_date)).dt.days
    raw = raw[raw.age >= 14].merge(pd.read_parquet(ROOT / 'products.parquet', columns=['product_id', 'category']),
                                   on='product_id', validate='many_to_one')
    categories = raw.groupby('customer_id').category.nunique()
    orders = raw.drop_duplicates('order_id').sort_values(['customer_id', 'age', 'order_id'])
    g = orders.groupby('customer_id', sort=False)
    n = g.size()
    age = g.age.min()
    gap = g.age.diff().groupby(orders.customer_id).median()
    ids = n.index[(n >= 2) & ((n <= 3) | categories.reindex(n.index).eq(1))]
    n, age, gap = n.loc[ids], age.loc[ids], gap.loc[ids]
    date = c.scoring_date.loc[ids]
    horizon = (date + pd.DateOffset(months=3) - date).dt.days
    due = (gap - age) * 90 / horizon
    displacement = due.to_numpy() - 45
    distance = np.abs(displacement)[:, None]
    centers = np.array([0, 15, 25, 32, 38, 45, 52, 60, 75, 100, 145, 220, 360])
    widths = np.array([20, 12, 8, 6, 5, 5, 6, 8, 14, 22, 38, 65, 110])
    shape = np.exp(-.5 * ((distance - centers) / widths) ** 2)
    diversity = categories.loc[ids].gt(1).to_numpy()
    contexts = np.column_stack([np.log1p(age) - 4.5, np.log1p(gap) - 4, np.log(n) - 1,
                                diversity, np.log1p(g.age.max().loc[ids]) - 5.5])
    # Partial pooling lets the same response curve describe both edges while
    # allowing asymmetry and departures for homogeneous or longer histories.
    matrix = np.column_stack([shape, .5 * shape * np.sign(displacement)[:, None], contexts,
                              .6 * shape * diversity[:, None], .6 * shape * (n.to_numpy() > 3)[:, None],
                              .35 * shape * contexts[:, :1]])
    return pd.DataFrame(matrix, index=ids), n, due


def run():
    c = load_cohorts()
    gates, controls = benchmark(c)
    x, n, due = quarter_shape(c)
    def predict(past, ref, gate, mode):
        fit = x.index.intersection(past.index)
        model = LogisticRegression(C=2, max_iter=500).fit(x.loc[fit], c.target.loc[fit])
        hold = x.index.intersection(ref.index)
        if mode == 'short':
            hold = hold[n.loc[hold] <= 3]
        elif mode == 'pure_long':
            hold = hold[n.loc[hold] > 3]
        # Personal due dates carry little information far outside this quarter.
        taper = expit((100 - (due.loc[hold] - 45).abs()) / 10)
        prior = logit(ref.loc[hold].clip(.001, .999))
        prediction = ref.copy()
        prediction.loc[hold] = expit(prior + .35 * taper * (model.decision_function(x.loc[hold]) - prior))
        return prediction
    def recipe(mode):
        return lambda past, ref, gate: predict(past, ref, gate, mode)
    evaluate(c, {name: recipe(name) for name in ('short', 'pure_long', 'pooled')},
             'quarter_symmetry', gates, controls)


if __name__ == '__main__':
    run()
