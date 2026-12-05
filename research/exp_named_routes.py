"""Score literal category routes and their projected dates across customer histories."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.special import expit, logit
from sklearn.linear_model import Ridge

from research.exp_personal_gap_states import score
from research.paired_validation import compare_predictions, public_sized_comparison

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT/'research/results'


def route_matrix(c):
    items = pd.read_parquet(ROOT/'orders.parquet',columns=['customer_id','order_id','order_date','product_id'])
    items = items.join(c.scoring_date,on='customer_id')
    items['age'] = (items.scoring_date-pd.to_datetime(items.order_date)).dt.days
    items = items[items.age>=14].merge(pd.read_parquet(ROOT/'products.parquet',columns=['product_id','category']),on='product_id',validate='many_to_one')
    cats = items.groupby(['customer_id','age','order_id','category']).size().rename('lines').reset_index()
    b = cats.sort_values(['lines','category'],ascending=[False,True]).drop_duplicates('order_id')
    b = b.sort_values(['customer_id','age','order_id'],ascending=[True,False,True]).copy()
    g = b.groupby('customer_id',sort=False)
    b['gap'] = -g.age.diff()
    b['state'] = pd.factorize(b.category,sort=True)[0]+1
    width = int(b.state.max())+1
    typical = g.gap.median()
    last = g.age.last()
    out = []
    names = []
    for offsets in [(0,), (0,1), (0,2), (0,1,2), (0,1,3), (0,1,2,3)]:
        token = sum(g.state.shift(j)*width**i for i,j in enumerate(offsets))
        events = b.loc[token.notna(),['customer_id','age','gap']].copy()
        events['code'] = token.dropna().astype(int)
        events['span'] = (g.age.shift(max(offsets))-b.age).loc[events.index]
        routes = events.groupby(['customer_id','code'],sort=False)
        events['return'] = -routes.age.diff()
        t = routes.agg(age=('age','min'),count=('age','size'),period=('return','median'),
                       span=('span','last'),after=('gap','median')).reset_index()
        row = c.index.get_indexer(t.customer_id)
        col, tokens = pd.factorize(t.code)
        pace = t.customer_id.map(typical)
        recency = t.customer_id.map(last)
        due = pace-t.age
        cycle = t.period-t.age
        def band(x):
            return np.exp(-.5*((x-45)/24)**2)
        values = {'frequency':np.log1p(t['count']), 'recent':np.exp(-t.age/90),
                  'last':(t.age==recency).astype(float),'days_since':np.exp(-(t.age-recency)/45),
                  'pace':band(due),'cycle':band(cycle),'route_gap':band(t.after-recency),
                  'begin':band(due-t.span),'next_cycle':band(cycle+t.span),
                  'short':np.exp(-t.span/14)*np.exp(-t.age/120)}
        for name,v in values.items():
            mat = sparse.csr_matrix((np.nan_to_num(v).astype('float32'),(row,col)),shape=(len(c),len(tokens)))
            mat.eliminate_zeros()
            out.append(mat)
            names.append(name)
    return out,np.array(names)


def run():
    c = pd.concat([pd.read_csv(ROOT/f,parse_dates=['scoring_date']) for f in ('train.csv','test.csv')]).set_index('customer_id')
    matrices, names = route_matrix(c)
    oof = ROOT/'research/oof'
    prior = pd.concat([*[pd.read_parquet(oof/f'january_fold_{i}.parquet').quarters for i in range(5)],
                       *[pd.read_parquet(oof/f'tail_predictions_{m}.parquet').lightgbm_plain_half for m in (2,3,4)]]).reindex(c.index)
    assert c.index.is_unique and prior.notna().all()
    months = c.scoring_date.dt.month.to_numpy()
    rows = []
    for m in (2,3,4):
        fit, hold = months<m, months==m
        if m==4 and not promote:
            break
        variants = [('presence', ['frequency','recent','last','days_since']), ('timing', ['pace','cycle','route_gap','begin','next_cycle','short']), ('joint', names)]
        for name, selected in variants:
            if m==4 and name!=winner:
                continue
            x = sparse.hstack([v for v,key in zip(matrices,names) if key in selected],format='csr')
            # Columns are arbitrary route IDs. Drop features without support
            # among fit customers before fitting any coefficients.
            keep = x[fit].getnnz(axis=0)>=35
            x = x[:,keep]
            p = prior[fit].to_numpy()
            var = np.maximum(p*(1-p),.04)
            model = Ridge(alpha=24,solver='lsqr',tol=1e-5).fit(x[fit],(c.target[fit]-p)/var,sample_weight=var)
            correction = model.predict(x[hold])
            base = prior[hold]
            pred = expit(logit(base.clip(.001,.999))+.7*correction)
            if m==4:
                sample = pd.read_csv(ROOT/'sample_submission.csv')[['customer_id']]
                sample['score'] = sample.customer_id.map(pred)
                assert sample.score.between(0,1).all() and set(sample.customer_id)==set(pred.index) and sample.customer_id.is_unique
                sample.to_csv(RESULTS/'named_routes_kaggle.csv',index=False)
                break
            y = c.target[hold]
            ap,buyers = score(y,pred)
            lo,hi = compare_predictions(y,base,pred,repetitions=600)
            stats = public_sized_comparison(y,base,pred,repetitions=600)
            rows.append(dict(month=m,variant=name,ap20=ap,buyers_top5000=buyers,delta_vs_tail=ap-score(y,base)[0],
                             ci_low=lo,ci_high=hi,subset_win_rate=stats['fraction_improved']))
        if m==2:
            winner = max(rows,key=lambda r:r['ap20'])['variant']
        if m==3:
            # The reference OOF scores are tail. Also require a point gain
            # of .001 over the documented stronger stability_gate on both folds.
            promote = all(r['ap20']>{2:.7789071,3:.7852502}[r['month']]+.001 and r['subset_win_rate']>=.70
                          for r in rows if r['variant']==winner)
    report = pd.DataFrame(rows)
    report.to_csv(RESULTS/'named_routes.csv',index=False)
    print(report[['month','variant','ap20','buyers_top5000']].to_string(index=False))


if __name__ == '__main__':
    run()
