"""Combine the persistent-department uplift and the recent-department clock."""
from math import isclose

import pandas as pd

from research.exp_department_exception import evaluate_increment, record_scores, supported_prediction
from research.exp_department_streak import features
from research.exp_personal_gap_states import RESULTS, score
from research.exp_phrase_gate import load_cohorts
from research.exp_shared_department import profile


def run():
    c = load_cohorts()
    jan, record, original = record_scores(c, include_original=True)
    mask, phase = profile(c)
    persistent = phase.index[mask['dominant']]
    recent, clocks = features(c)['clock_change']
    assert persistent.intersection(recent).empty
    past = pd.concat([jan, original[2], original[3]])
    before = pd.concat(original.values(), verify_integrity=True)
    checks = [
        pd.read_csv(RESULTS / f'{name}.csv').query('variant == @variant').set_index('month')
        for name, variant in [('department_edges', 'unpooled'), ('department_streak', 'clock_change')]
    ]

    def combined(history, ref):
        old = before.loc[ref.index]
        # Averaging the logits at .65 and 1 is the same as a single .825 uplift.
        steady = supported_prediction(c, past.loc[history.index], old, persistent, phase, weight=.825)
        switched = supported_prediction(c, history, ref, recent, clocks, direction='signed')
        month = c.scoring_date.loc[ref.index[0]].month
        if month in (2, 3):
            for pred, expected in zip((steady, switched), checks):
                ap, k = score(c.target.loc[ref.index], pred)
                assert isclose(ap, expected.loc[month, 'ap20'], abs_tol=1e-12, rel_tol=0)
                assert k == expected.loc[month, 'buyers']
        pred = steady.copy()
        changed_group = recent.intersection(ref.index)
        pred.loc[changed_group] = switched.loc[changed_group]
        return pred

    evaluate_increment(c, jan, record, {'persistent_and_recent': combined}, 'department_clocks')


if __name__ == '__main__':
    run()
