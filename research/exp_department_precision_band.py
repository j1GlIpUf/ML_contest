"""Refine rankings where historical within-bin precision falls below 90 percent."""
import numpy as np
from sklearn.isotonic import IsotonicRegression
from research.exp_department_extension import confirmation, specialist
from research.exp_department_shrinkage import make_predictor
from research.exp_elastic_histories import trial
from research.exp_phrase_gate import load_cohorts
from research.exp_pure_department_donor import data


def first_uncertain_rank(c, history):
    # Rank separately in each fit month so changes in overall calibration
    # do not shift which earlier customers occupy a given rank band.
    rank = history.groupby(c.scoring_date.loc[history.index]).rank(ascending=False,pct=True,method='first')
    bins = np.minimum((rank*100).astype(int),99)
    precision = c.target.loc[history.index].groupby(bins).mean()
    mass = bins.value_counts().loc[precision.index]
    smooth = IsotonicRegression(increasing=False).fit_transform(precision.index,precision,sample_weight=mass)
    return int(np.flatnonzero(smooth < .90)[0]) / 100


def run():
    c = load_cohorts()
    strength = make_predictor(c)
    pure,mixed,features,due = data(c)
    def predict(history,ref):
        eligible = history.index.intersection(pure.append(mixed))
        hold = ref.index.intersection(pure)
        start = first_uncertain_rank(c,history)
        adjusted = strength(history,ref)['half']
        def reorder(original):
            expert = specialist(c,features,eligible,hold,original,due)
            ranked = original.sort_values(ascending=False,kind='stable')
            band = ranked.iloc[round(len(ref)*start):round(len(ref)*.20)]
            ordering = expert.loc[band.index].sort_values(kind='stable').index
            pred = original.copy()
            pred.loc[ordering] = np.sort(band.to_numpy())
            return pred
        print(f'Historical 90% precision ends near rank {round(start*len(ref))}',flush=True)
        return {'band':reorder(ref),'strength_only':adjusted,'combined':reorder(adjusted)}
    trial(c,predict,'department_precision_band',reference=confirmation)


if __name__ == '__main__':
    run()
