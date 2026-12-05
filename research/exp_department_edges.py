"""Share evidence between the two forecast-window edges in the record subgroup."""
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from research.exp_department_exception import evaluate_increment, record_scores, supported_prediction
from research.exp_phrase_gate import load_cohorts
from research.exp_shared_department import profile


def run():
    c = load_cohorts()
    jan, record, original = record_scores(c, include_original=True)
    mask, x = profile(c)
    members = x.index[mask['dominant']]
    earlier = pd.concat([jan, original[2], original[3]])
    before = pd.concat(original.values(), verify_integrity=True)
    # The nine equally paired kernels are centred around the quarter midpoint.
    reflected = x.to_numpy()[:, ::-1]
    even = pd.DataFrame(.5 * (x.to_numpy() + reflected), index=x.index)
    partial = pd.concat([even.add_prefix('even_'), (.45 * (x - even)).add_prefix('odd_')], axis=1)
    def recipe(block, weight):
        def predict(history, ref):
            old = before.loc[ref.index]
            revised = supported_prediction(c, earlier.loc[history.index], old, members, block, weight=weight)
            hold = ref.index.intersection(members)
            pred = ref.copy()
            # Preserve the confirmed uplift and average in evidence from the revised clock.
            pred.loc[hold] = expit(.5 * logit(ref.loc[hold]) + .5 * logit(revised.loc[hold]))
            return pred
        return predict
    variants = {'symmetric': recipe(even, 1.), 'partial': recipe(partial, 1.),
                'unpooled': recipe(x, 1.)}
    evaluate_increment(c, jan, record, variants, 'department_edges')


if __name__ == '__main__':
    run()
