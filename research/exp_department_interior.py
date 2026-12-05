"""Use timing estimates for single-department buyers only within a fixed top-ranked set."""
import numpy as np
from research.exp_department_extension import confirmation, specialist
from research.exp_elastic_histories import trial
from research.exp_phrase_gate import load_cohorts
from research.exp_pure_department_donor import data


def order_inside(ref, estimate, fraction):
    inside = ref.nlargest(round(len(ref)*fraction),keep='first').index
    sorted_ids = estimate.loc[inside].sort_values(kind='stable').index
    candidate = ref.copy()
    candidate.loc[sorted_ids] = np.sort(ref.loc[inside].to_numpy())
    return candidate


def run():
    c = load_cohorts()
    pure,mixed,features,due = data(c)
    def predict(history,ref):
        earlier = history.index.intersection(pure.append(mixed))
        hold = ref.index.intersection(pure)
        timing = specialist(c,features,earlier,hold,ref,due)
        return {name:order_inside(ref,timing,fraction) for name,fraction in
                [('top10',.10),('top15',.15),('top20',.20)]}
    trial(c,predict,'department_interior',reference=confirmation)


if __name__ == '__main__':
    run()
