"""Test whether basket features transfer to customers outside the 4–15 receipt cohort."""
import numpy as np

from research.exp_basket_return import clock
from research.exp_family_revisits import benchmark, evaluate
from research.exp_phrase_gate import load_cohorts
from research.exp_similar_items import matrices
from research.exp_tempo_replay import features, rerank


def run():
    c = load_cohorts()
    gates,controls = benchmark(c)
    order_range = (4,10**6)
    x = features(c,clock,order_range).add_prefix('clock_').join(matrices(c,order_range)['receipt'])
    order_count = np.rint(7*np.exp(x.iloc[:,11]))
    long = x.loc[order_count>=16]

    def separate(past,ref,gate):
        return rerank(long,c.target,past.index,past,ref)

    def shared(past,ref,gate):
        full = rerank(x,c.target,past.index,past,gate)
        slots = gate.index[gate.rank(ascending=False,method='first').between(1501,7500)].intersection(long.index)
        pred = ref.copy()
        pred.loc[full.loc[slots].sort_values(kind='stable').index] = np.sort(ref.loc[slots].to_numpy())
        return pred

    def joint(past,ref,gate):
        return rerank(x,c.target,past.index,past,gate)

    evaluate(c,{'long_only':separate,'shared_long_only':shared,'all_4_plus':joint},'long_baskets',gates,controls)


if __name__=='__main__':
    run()
