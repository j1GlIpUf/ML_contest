"""Reorder an interior shortlist using earlier shoppers' renewal and basket evidence."""
import numpy as np
from research.exp_basket_depletion import data, design
from research.exp_elastic_histories import trial
from research.exp_phrase_gate import load_cohorts
from research.exp_skipped_cycles import build
from research.exp_department_exception import supported_prediction


def reorder(ref, candidate, members):
    # The 17% cutoff leaves a buffer to the metric's 20% boundary on subsets.
    original = ref.sort_values(ascending=False,kind='stable')
    ids = original.iloc[:int(.17*len(original))].index.intersection(members,sort=False)
    slots = ref.loc[ids].sort_values(kind='stable').to_numpy()
    order = candidate.loc[ids].sort_values(kind='stable').index
    pred = ref.copy()
    pred.loc[order] = slots
    return pred


def run():
    c = load_cohorts()
    members, cycles = build(c)
    baskets = data(c)
    def predict(history,ref):
        spends = design(c,baskets,history.index)['basket'].add_prefix('size_')
        base = cycles['one_cycle'].add_prefix('single_')
        additions = cycles['difference'].add_prefix('miss_')
        # Train on comparable higher-propensity shoppers from earlier months.
        ranks = history.groupby(c.scoring_date.loc[history.index]).rank(pct=True)
        top = history[ranks >= .65]
        frames = {'cycle':base.join(additions), 'basket':spends, 'combined':base.join(additions).join(spends)}
        variants = {}
        for name,x in frames.items():
            raw = supported_prediction(c,top,ref,members,x,direction='signed',weight=1.)
            variants[name] = reorder(ref,raw,members)
        return variants
    trial(c,predict,'shortlist_renewal')


if __name__ == '__main__':
    run()
