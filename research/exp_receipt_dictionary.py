"""Learn residual purchase odds for recurring item prices and checkout conditions."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.special import expit, logit
from sklearn.linear_model import Ridge
from sklearn.preprocessing import normalize

from research.exp_span_clocks import ROOT
from research.rerank import compare

CACHE = ROOT / '.checkpoints/tail6_notebook'
WORK = ROOT / '.checkpoints/round8'


def receipt_views(cohort):
    items = pd.read_parquet(ROOT / 'orders.parquet').join(cohort.scoring_date, on='customer_id')
    items['age'] = (items.scoring_date - pd.to_datetime(items.order_date)).dt.days
    items = items.loc[items.age >= 14].merge(pd.read_parquet(ROOT / 'products.parquet'), on='product_id')
    ids = cohort.index.get_indexer(items.customer_id)
    recent = np.exp(-(items.age - 14) / 90)
    price = np.log1p(items.paid_price).mul(5).round().astype(int).astype(str)
    promo = items.discount_percent.astype(int).astype(str) + '/' + items.loyalty_percent.astype(int).astype(str)
    terms = {
        'checkout': [items.paid_price.round(4), promo, items.category2 + '/' + promo, price + '/' + promo],
        'assortment': [items.product_id, items.brand, items.category2 + '/' + items.brand,
                       items.gender_product + '/' + items.category2 + '/' + price],
    }
    views = {}
    for name, tokens in terms.items():
        blocks = []
        for token in tokens:
            # The vocabulary only assigns column IDs. A term absent in fit gets coefficient zero.
            code, unique = pd.factorize(token.fillna('missing'))
            for weights in [np.ones(len(ids)), recent]:
                matrix = sparse.csr_matrix((weights, (ids, code)), shape=(len(cohort), len(unique)))
                matrix.data = np.log1p(matrix.data)
                blocks.append(normalize(matrix))
        views[name] = sparse.hstack(blocks, format='csr')
    return views


def evaluate(cohort, views, name):
    jan = [pd.read_parquet(ROOT / f'research/oof/january_fold_{i}.parquet').quarters for i in range(5)]
    later = [pd.read_parquet(ROOT / f'research/oof/tail_predictions_{m}.parquet').lightgbm_plain_half for m in (2, 3, 4)]
    prior = pd.concat(jan + later).reindex(cohort.index).clip(1e-5, 1-1e-5)
    month = cohort.scoring_date.dt.month
    result = []
    WORK.mkdir(parents=True, exist_ok=True)
    for m in (2, 3, 4):
        train, test = month < m, month == m
        p = prior[train]
        variance = (p*(1-p)).clip(lower=.04)
        n = pd.read_parquet(CACHE / f'features_{m}.parquet', columns=['n_orders']).n_orders
        for variant, x in views.items():
            if m == 4 and variant != best['variant']:
                continue
            fit = Ridge(alpha=12, solver='lsqr', tol=.001).fit(
                x[train.to_numpy()], (cohort.target[train]-p)/variance, sample_weight=variance)
            change = fit.predict(x[test.to_numpy()])
            for weight in (.35, .8):
                pred = expit(logit(prior[test]) + weight*change)
                if m < 4:
                    result.append(dict(month=m, variant=variant, weight=weight,
                        **compare(cohort.target[test].astype(int), pred, prior[test], n)))
                elif weight == best['weight']:
                    pred.rename('score').to_frame().to_parquet(WORK / f'{name}_april.parquet')
        if m < 4:
            pd.DataFrame(result).to_csv(ROOT / f'research/results/{name}.csv', index=False)
        if m == 2:
            best = max(result, key=lambda r:r['ap20'])
        if m == 3:
            check = next(r for r in result if r['month']==3 and r['variant']==best['variant'] and r['weight']==best['weight'])
            print(name, best, check, flush=True)
            if best['ap20'] <= .7785233428848994 or check['ap20'] <= .785118034003418:
                break


if __name__ == '__main__':
    clients = pd.read_parquet(CACHE / 'cohorts.parquet')
    evaluate(clients, receipt_views(clients), 'receipt_dictionary')
