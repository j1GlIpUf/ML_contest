"""Pool short and medium purchase histories for department and item-similarity clocks."""
import numpy as np

from research.exp_ambiguous_baskets import forecasts
from research.exp_phrase_gate import evaluate, load_cohorts
from research.exp_similar_items import matrices
from research.exp_tempo_replay import features


def clock(age, counts, horizon):
    state = counts.argmax(axis=1)[None,:]
    return np.r_[forecasts(age,state,horizon)[0], np.log(len(age)/7)]


def run():
    c = load_cohorts()
    order_range = (4,15)
    dates = features(c,clock,order_range).add_prefix('clock_')
    items = matrices(c,order_range)['receipt']
    assert set(dates.index)==set(items.index)
    evaluate(c,{'category':dates,'category_and_items':dates.join(items)},'basket_return')


if __name__=='__main__':
    run()
