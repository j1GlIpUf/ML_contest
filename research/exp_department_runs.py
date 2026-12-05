"""Measure quarter-edge and centre signals on consecutive runs of the same department."""
import numpy as np
import pandas as pd

from research.exp_basket_return import clock
from research.exp_family_revisits import benchmark, evaluate
from research.exp_personal_gap_states import ROOT
from research.exp_phrase_gate import load_cohorts
from research.exp_similar_items import matrices
from research.exp_tempo_replay import features, rerank


def department_runs(cohorts, ids):
    keys = ['customer_id', 'age', 'order_id']
    raw = pd.read_parquet(ROOT / 'orders.parquet', columns=['customer_id', 'order_id', 'order_date', 'product_id'])
    raw = raw[raw.customer_id.isin(ids)].join(cohorts.scoring_date, on='customer_id')
    raw['age'] = (raw.scoring_date - pd.to_datetime(raw.order_date)).dt.days
    raw = raw[raw.age >= 14].merge(pd.read_parquet(ROOT / 'products.parquet', columns=['product_id', 'category']),
                                   on='product_id', validate='many_to_one')
    counts = raw.groupby(keys + ['category']).size().unstack(fill_value=0)
    # Use the same tie-break and within-day ordering as the champion.
    orders = counts.idxmax(axis=1).rename('department').reset_index().sort_values(keys)
    by = orders.groupby('customer_id', sort=False)
    orders['run'] = orders.department.ne(by.department.shift()).cumsum()
    runs = orders.groupby(['customer_id', 'run'], sort=False).agg(
        newest=('age', 'min'), oldest=('age', 'max'), length=('age', 'size')).reset_index()
    groups = runs.groupby('customer_id', sort=False)
    last = groups.first().reindex(ids)
    horizon = (cohorts.scoring_date.loc[ids] + pd.DateOffset(months=3) - cohorts.scoring_date.loc[ids]).dt.days
    order_gap = by.age.diff().groupby(orders.customer_id).median().reindex(ids)
    compressed = (by.size() > groups.size()).reindex(ids)
    changes = {}
    ordinary = {}

    def encode(output, name, due):
        phase = due / horizon
        # The training cohort has a central plateau and two narrow troughs.
        output[name + '_interior'] = ((phase > .10) & (phase < .90)).astype(float)
        output[name + '_centre'] = np.exp(-.5 * ((phase - .5) / .23) ** 2)
        output[name + '_edge'] = np.exp(-.5 * (np.minimum(abs(phase), abs(1 - phase)) / .085) ** 2)

    encode(ordinary, 'order', order_gap - last.newest)
    for anchor in ('newest', 'oldest'):
        gap = groups[anchor].diff().groupby(runs.customer_id).median().reindex(ids)
        encode(changes, anchor, gap - last[anchor])
    # Time spent between two runs can differ from either start-to-start or end-to-end.
    between = (runs.newest - groups.oldest.shift()).groupby(runs.customer_id).median().reindex(ids)
    encode(changes, 'between', between - last.newest)
    changes['run_duration'] = np.log1p(last.oldest - last.newest)
    changes['last_length'] = np.log(last.length)
    changes['compression'] = np.log(by.size() / groups.size()).reindex(ids)
    return (pd.DataFrame(ordinary, index=ids).fillna(0),
            pd.DataFrame(changes, index=ids).fillna(0).mul(compressed, axis=0))


def run():
    c = load_cohorts()
    gates, controls = benchmark(c)
    core = features(c, clock, (4, 15)).add_prefix('clock_').join(matrices(c, (4, 15))['receipt'])
    ordinary, changes = department_runs(c, core.index)

    def recipe(block):
        design = core.join(block)
        return lambda past, ref, gate: rerank(design, c.target, past.index, past, gate)

    variants = {'order_edges': recipe(ordinary), 'runs': recipe(changes), 'runs_and_edges': recipe(changes.join(ordinary))}
    evaluate(c, variants, 'department_runs', gates, controls)


if __name__ == '__main__':
    run()
