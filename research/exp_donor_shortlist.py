"""Use donor evidence only to order customers already well inside the record's shortlist."""
import numpy as np
from research.exp_elastic_histories import trial
from research.exp_phrase_gate import load_cohorts
from research.exp_pure_department_donor import predictor


def run():
    c = load_cohorts()
    estimate = predictor(c)
    def predict(history,ref):
        suggestion = estimate(history,ref)['combined']
        methods = {}
        for pct in (.15,.19):
            ids = ref.nlargest(round(len(ref)*pct),keep='first').index
            keys = suggestion.loc[ids].sort_values(kind='stable').index
            pred = ref.copy()
            pred.loc[keys] = np.sort(ref.loc[ids].to_numpy())
            methods[f'top_{int(pct*100)}'] = pred
        return methods
    trial(c,predict,'donor_shortlist')


if __name__ == '__main__':
    run()
