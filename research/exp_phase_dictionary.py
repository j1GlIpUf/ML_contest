"""Fit smooth corrections to the expected purchase date conditional on category suffixes."""
import numpy as np
import pandas as pd
from scipy import sparse

from research.exp_receipt_dictionary import CACHE, ROOT, evaluate


def phase_views(clients):
    items = pd.read_parquet(ROOT / 'orders.parquet').merge(
        pd.read_parquet(ROOT / 'products.parquet', columns=['product_id','category']), on='product_id')
    items = items.join(clients.scoring_date, on='customer_id')
    items['age'] = (items.scoring_date-pd.to_datetime(items.order_date)).dt.days
    counts = items.loc[items.age >= 14].groupby(['customer_id','age','order_id','category']).size().rename('lines').reset_index()
    b = counts.sort_values(['lines','category'], ascending=[False,True]).drop_duplicates('order_id')
    b = b.sort_values(['customer_id','age','order_id'], ascending=[True,False,True])
    g = b.groupby('customer_id')
    b['position'] = g.cumcount(ascending=False)
    b['gap'] = -g.age.diff()
    period = g.gap.median().reindex(clients.index).to_numpy()
    slots = b[b.position<8].pivot(index='customer_id', columns='position', values=['age','category']).reindex(clients.index)
    ages = slots.age.astype(float).to_numpy()
    cats = slots.category.fillna('').to_numpy()
    n = g.size().reindex(clients.index).to_numpy()
    length = np.digitize(n,[2,4,7,12,20])
    rows = np.arange(len(n))
    # Form AAB / ABA / ABC type codes, independent of literal department names.
    shape = np.zeros(len(n), dtype=int)
    roles = []
    for j in range(6):
        role = (cats[:,j,None]==cats[:,:j+1]).argmax(axis=1)
        shape = shape*7 + np.where(cats[:,j]=='',6,role)
        roles.append(shape.copy())
    output = {}
    for kind in ['relative','literal']:
        matrices = []
        for j in range(6):
            if kind == 'relative':
                contexts = [roles[min(j+2,5)], length*1000+roles[2]]
            else:
                contexts = [pd.factorize(cats[:,0] + '/' + cats[:,j])[0],
                            pd.factorize(cats[:,j])[0]*10+length]
            for context in contexts:
                code, levels = pd.factorize(context)
                # Linear interpolation between day bins, with separate early and late tails.
                for x in [period-ages[:,j], ages[:,j]]:
                    valid = np.isfinite(x)
                    pos = (np.clip(x[valid], -120, 210)+120)/15
                    lo = pos.astype(int)
                    frac = pos-lo
                    rr = rows[valid]
                    cc = code[valid]*24+lo
                    matrix = sparse.csr_matrix((np.r_[1-frac,frac], (np.r_[rr,rr],np.r_[cc,cc+1])),
                                               shape=(len(n),len(levels)*24))
                    matrices.append(matrix)
        output[kind] = sparse.hstack(matrices, format='csr')
    return output


if __name__ == '__main__':
    cohort = pd.read_parquet(CACHE / 'cohorts.parquet')
    evaluate(cohort, phase_views(cohort), 'phase_dictionary')
