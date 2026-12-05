"""Measure excess recent assortment novelty relative to random receipt order for the same shopper."""
import numpy as np
import pandas as pd
from scipy.special import gammaln
from research.exp_department_exception import receipts_by_category, supported_prediction
from research.exp_elastic_histories import trial
from research.exp_phrase_gate import load_cohorts


def features(c):
    raw = receipts_by_category(c)
    keys = ['customer_id','age','order_id']
    order = raw[keys].drop_duplicates().sort_values(keys)
    order['r'] = order.groupby('customer_id').cumcount()
    n = order.groupby('customer_id').size()
    ids = n.index[n>=4]
    b = raw[raw.customer_id.isin(ids)].merge(order,on=keys,validate='many_to_one')
    views = {}
    for field in ('brand','category2','gender_product'):
        distinct = b[['customer_id','r',field]].drop_duplicates()
        a = distinct.groupby(['customer_id',field]).r.agg(f='size', first='min', last='max').reset_index()
        N = a.customer_id.map(n).to_numpy()
        F = a.f.to_numpy()
        features = {}
        for depth in (1,3):
            # For each token, probability that all f appearances fall in the
            # last q receipts of a uniform permutation of that person's orders.
            q = np.minimum(depth, N//2)
            possible = F<=q
            null = np.zeros(len(a))
            u, v, f = q[possible], N[possible], F[possible]
            null[possible] = np.exp(gammaln(u+1)-gammaln(u-f+1)+gammaln(v-f+1)-gammaln(v+1))
            group = a.customer_id
            expected = pd.Series(null).groupby(group).sum()
            denom = np.sqrt(expected+1)
            recent = a['last'].lt(q).groupby(group).sum()
            early = a['first'].ge(N-q).groupby(group).sum()
            # Residualize the number of receipts' distinct tokens to account
            # for a final basket that simply contains more product types.
            token_slots = distinct.groupby('customer_id').size()
            latest_slots = distinct[distinct.r < distinct.customer_id.map(n).floordiv(2).clip(upper=depth)].groupby('customer_id').size()
            slot_ratio = (latest_slots+1)/(token_slots*n.loc[ids].floordiv(2).clip(upper=depth)/n.loc[ids]+1)
            features[f'new_{depth}'] = (recent-expected)/denom
            features[f'change_{depth}'] = (recent-early)/denom
            features[f'per_slot_{depth}'] = (recent-expected*slot_ratio)/denom
        views[field] = pd.DataFrame(features,index=ids).clip(-4,4).add_prefix(field+'_')
    return ids,views


def run():
    c = load_cohorts()
    members,views = features(c)
    def predict(history,ref):
        blocks = {'brands':views['brand'], 'types':views['category2'].join(views['gender_product']),
                  'joint':pd.concat(views.values(),axis=1)}
        return {key:supported_prediction(c,history,ref,members,x,direction='signed') for key,x in blocks.items()}
    trial(c,predict,'assortment_rarity')


if __name__ == '__main__':
    run()
