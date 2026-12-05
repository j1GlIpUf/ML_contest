"""Restrict a second specialist to within-shortlist ordering after reinforcing the persistent-department uplift."""
import numpy as np
from scipy.special import expit, logit
from research.exp_elastic_histories import trial
from research.exp_family_revisits import benchmark
from research.exp_phrase_gate import load_cohorts
from research.exp_pure_department_donor import predictor


def run():
    c = load_cohorts()
    _, original = benchmark(c)
    donor = predictor(c)
    def predict(history,ref):
        m = c.scoring_date.loc[ref.index[0]].month
        old = original[m].loc[ref.index]
        base = logit(ref.clip(.001,.999))
        signal = base-logit(old.clip(.001,.999))
        active = signal.abs()>1e-12
        reinforced = ref.copy()
        reinforced[active] = expit((base+(.825/.65-1)*signal)[active])
        estimated = donor(history,reinforced)['combined']
        # Only reorder existing score slots in the interior. An expert
        # trained on this sparse group cannot add extra shortlist entrants.
        ids = reinforced.nlargest(round(.15*len(ref)),keep='first').index
        pred = reinforced.copy()
        ordering = estimated.loc[ids].sort_values(kind='stable').index
        pred.loc[ordering] = np.sort(reinforced.loc[ids].to_numpy())
        return {'reinforced':reinforced, 'with_donor':pred}
    trial(c,predict,'department_confirmation')


if __name__ == '__main__':
    run()
