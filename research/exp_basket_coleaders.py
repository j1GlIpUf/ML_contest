"""Look for overlooked repeat departments when a receipt has multiple joint leaders."""
import numpy as np
from research.exp_department_exception import receipts_by_category
from research.exp_department_extension import confirmation, specialist
from research.exp_elastic_histories import trial
from research.exp_phrase_gate import load_cohorts
from research.exp_pure_department_donor import data


def run():
    c = load_cohorts()
    donors, focal, x, due = data(c)
    raw = receipts_by_category(c)
    g = raw.groupby(['customer_id', 'age', 'order_id', 'category'])
    n = g.size().unstack(fill_value=0)
    spend = g.paid_price.sum().unstack(fill_value=0)
    key = 'customer_id'
    repeat = n.groupby(level=key).size().ge(4)
    seen = n.gt(0).groupby(level=key).all()
    tied = n.eq(n.max(axis=1),axis=0).groupby(level=key).all()
    budget = spend.eq(spend.max(axis=1),axis=0).groupby(level=key).all()
    masks = {'counts':tied.any(axis=1), 'spending':budget.any(axis=1), 'both':(seen & tied & budget).any(axis=1)}
    groups = {name:flag.index[repeat & flag].difference(donors.append(focal)) for name, flag in masks.items()}
    donors = donors.append(focal)
    def predict(history,ref):
        out = {}
        for name,ids in groups.items():
            train = history.index.intersection(donors.append(ids))
            hold = ref.index.intersection(ids)
            out[name] = specialist(c,x,train,hold,ref,due)
        return out
    trial(c,predict,'basket_coleaders',reference=confirmation)


if __name__ == '__main__':
    run()
