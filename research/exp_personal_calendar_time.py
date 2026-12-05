"""Measure purchase gaps in personal weekday or within-month shopping opportunities."""
import numpy as np
import pandas as pd
from research.exp_department_exception import supported_prediction
from research.exp_elastic_histories import trial
from research.exp_personal_gap_states import ROOT
from research.exp_phrase_gate import load_cohorts


def phase_vectors(due):
    return np.column_stack([np.exp(-.5*((due-center)/width)**2)
                            for center, width in [(-15, 12), (0, 8), (17, 12), (45, 22),
                                                  (73, 12), (90, 8), (105, 12)]])


def inputs(c):
    b = pd.read_parquet(ROOT / 'orders.parquet', columns=['customer_id', 'order_id', 'order_date']).drop_duplicates('order_id')
    b['date'] = pd.to_datetime(b.order_date)
    b = b[(b.customer_id.map(c.scoring_date)-b.date).dt.days >= 14].sort_values(['customer_id', 'date', 'order_id'])
    horizons = c.scoring_date + pd.DateOffset(months=3)
    calendar = pd.date_range(b.date.min(), horizons.max(), freq='D')
    ix = c.index.get_indexer(b.customer_id)
    day = calendar.get_indexer(b.date)
    start = calendar.get_indexer(c.scoring_date)
    stop = calendar.get_indexer(horizons)
    first = np.full(len(c), len(calendar))
    np.minimum.at(first, ix, day)
    distinct = ~b.duplicated(['customer_id', 'date']).to_numpy()
    n = b.groupby('customer_id').size().loc[c.index]
    def due_position(event_day, begin, end):
        s = pd.Series(event_day, index=b.index)
        groups = s.groupby(b.customer_id)
        gap = groups.diff().groupby(b.customer_id).median().reindex(c.index)
        latest = groups.last().reindex(c.index)
        return 90*(latest + gap - begin)/(end-begin)
    baseline = phase_vectors(due_position(day, start, stop).to_numpy())
    frames = {}
    for key, bin_codes in [('weekday', calendar.weekday.to_numpy()),
                           ('pay_cycle', ((calendar.day.to_numpy()-1)//7).clip(max=3))]:
        size = int(bin_codes.max()) + 1
        counts = np.zeros((len(c), size))
        np.add.at(counts, (ix[distinct], bin_codes[day[distinct]]), 1)
        cum = np.vstack([np.zeros((1, size)), np.eye(size)[bin_codes].cumsum(axis=0)])
        # Exposure starts on the first purchase and ends at the observation cutoff.
        exposure = cum[start-13] - cum[first]
        pooled_rate = (1+counts.sum(axis=1))/(14+exposure.sum(axis=1))
        relative = (counts + 4) / (pooled_rate[:, None]*exposure + 4)
        def transform(users, days):
            return np.einsum('ij,ij->i', relative[users], cum[days])
        people = np.arange(len(c))
        alternate = phase_vectors(due_position(transform(ix, day), transform(people, start),
                                               transform(people, stop)).to_numpy())
        contrasts = np.nan_to_num(alternate - baseline)
        frames[key] = pd.DataFrame(contrasts, index=c.index).add_prefix(key+'_')
    return n, frames


def run():
    c = load_cohorts()
    n, frames = inputs(c)
    members = n.index[n.between(2, 15)]
    def predict(history, ref):
        variants = dict(frames)
        variants['both'] = frames['weekday'].join(frames['pay_cycle'])
        return {name: supported_prediction(c, history, ref, members, x, direction='signed')
                for name, x in variants.items()}
    trial(c, predict, 'personal_calendar_time')


if __name__ == '__main__':
    run()
