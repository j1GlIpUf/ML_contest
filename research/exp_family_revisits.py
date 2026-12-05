"""Evaluate revisits to a subcategory and to similarly priced substitutes across receipts."""
import numpy as np
import pandas as pd

from research.exp_basket_return import clock
from research.exp_personal_gap_states import ROOT, OOF, RESULTS, score
from research.exp_phrase_gate import load_cohorts
from research.exp_similar_items import matrices
from research.exp_tempo_replay import features, rerank
from research.paired_validation import compare_predictions, public_sized_comparison


def revisits(c):
    raw = pd.read_parquet(ROOT/'orders.parquet').join(c.scoring_date,on='customer_id')
    raw['age'] = (raw.scoring_date-pd.to_datetime(raw.order_date)).dt.days
    raw = raw[raw.age>=14]
    counts = raw.groupby('customer_id').order_id.nunique()
    raw = raw[raw.customer_id.isin(counts[counts>=4].index)].merge(pd.read_parquet(ROOT/'products.parquet'),
                                on='product_id',validate='many_to_one')
    receipts = raw[['customer_id','order_id','age']].drop_duplicates()
    pieces = []
    for name,fields in [('subcategory',['category2','gender_product']),('family',['category2','gender_product','brand'])]:
        key = ['customer_id',*fields]
        v = raw.groupby(key+['age'],dropna=False).agg(price=('paid_price','median'),
                            nsku=('product_id','nunique'),sku=('product_id','min')).reset_index()
        v = v.sort_values('age',ascending=False)
        g = v.groupby(key,dropna=False)
        v['delay'] = -g.age.diff()
        previous_price = g.price.shift()
        low = np.minimum(previous_price,v.price)
        high = np.maximum(previous_price,v.price)
        v['similar'] = v.delay.notna() & (high<=1.25*low) & (v.sku.ne(g.sku.shift())|v.nsku.gt(1)|g.nsku.shift().gt(1))
        v['repeat'] = v.delay.notna()
        last_age = receipts.groupby('customer_id').age.min()
        out = pd.DataFrame(index=counts.index[counts>=4])
        for label,subset in [('any',v[v.repeat]),('substitute',v[v.similar])]:
            group = subset.groupby('customer_id')
            n = group.size().reindex(out.index,fill_value=0)
            unique_days = subset.drop_duplicates(['customer_id','age']).groupby('customer_id').size()
            out[label+'_frequency'] = np.log1p(n/counts.loc[out.index])
            out[label+'_fraction_days'] = unique_days/receipts.drop_duplicates(['customer_id','age']).groupby('customer_id').size()
            out[label+'_recent'] = np.exp(-group.age.min()/90)
            out[label+'_last'] = group.age.min().eq(last_age).astype(float)
            # Estimate when the most recently revisited item family is due again.
            latest = subset.sort_values(['age',*fields]).drop_duplicates('customer_id').set_index('customer_id')
            out[label+'_window'] = np.exp(-.5*((latest.delay-latest.age-45)/22)**2)
            med = group.delay.median()
            out[label+'_typical_window'] = np.exp(-.5*((med-group.age.min()-45)/22)**2)
        pieces.append(out.fillna(0).add_prefix(name+'_'))
    return counts,pieces


def benchmark(c):
    order_range = (4,15)
    old = features(c,clock,order_range).add_prefix('clock_').join(matrices(c,order_range)['receipt'])
    past = pd.concat([pd.read_parquet(OOF/f'january_fold_{i}.parquet').quarters for i in range(5)])
    gates,controls = {},{}
    for month in (2,3,4):
        hold = c.index[c.scoring_date.dt.month==month]
        if month<4:
            ref = pd.read_parquet(OOF/f'stability_gate_{month}.parquet').score.loc[hold]
        else:
            ref = pd.read_csv(RESULTS/'stability_gate_kaggle.csv').set_index('customer_id').score.loc[hold]
        controls[month] = rerank(old,c.target,past.index,past,ref)
        gates[month] = ref
        past = pd.concat([past,ref])
    expected = pd.read_csv(RESULTS/'basket_return.csv').query("variant=='category_and_items'").set_index('month')
    for m in (2,3):
        ap,k = score(c.target.loc[controls[m].index],controls[m])
        assert abs(ap-expected.loc[m,'ap20'])<1e-12 and k==expected.loc[m,'buyers']
    official = pd.read_csv(RESULTS/'basket_return_kaggle.csv').set_index('customer_id').score
    assert np.allclose(controls[4].loc[official.index],official,atol=1e-14,rtol=0)
    return gates,controls


def evaluate(c, variants, experiment, gates, controls, *, export_trial=False):
    """Apply each recipe; choose on February and transfer unchanged to March."""
    prior = pd.concat([pd.read_parquet(OOF/f'january_fold_{i}.parquet').quarters for i in range(5)])
    rows = []
    for m in (2,3,4):
        control = controls[m]
        for name,recipe in variants.items():
            if m==4 and (name!=winner or (not improved and not export_trial)):
                continue
            pred = recipe(prior,control,gates[m])
            assert pred.index.equals(control.index) and pred.between(0,1).all()
            if m==4:
                sample = pd.read_csv(ROOT/'sample_submission.csv')
                sample['score'] = sample.customer_id.map(pred)
                assert sample.customer_id.is_unique and set(sample.customer_id)==set(pred.index)
                assert len(sample)==25000 and sample.score.between(0,1).all()
                sample.to_csv(RESULTS/f'{experiment}_kaggle.csv',index=False)
                break
            y = c.target.loc[control.index]
            ap,buyers = score(y,pred)
            lo,hi = compare_predictions(y,control,pred,repetitions=800)
            sim = public_sized_comparison(y,control,pred,repetitions=800)
            rows.append(dict(month=m,variant=name,ap20=ap,buyers=buyers,
                             delta=ap-score(y,control)[0],ci_low=lo,ci_high=hi,
                             win_rate=sim['fraction_improved'],control_public=0.77608))
        if m==2:
            winner = max(rows,key=lambda r:r['ap20'])['variant']
        if m==3:
            improved = all(r['delta']>0 for r in rows if r['variant']==winner)
        prior = pd.concat([prior,gates[m]])
    report = pd.DataFrame(rows)
    report.to_csv(RESULTS/f'{experiment}.csv',index=False)
    print(report.to_string(index=False))


def run():
    c = load_cohorts()
    gates,control = benchmark(c)
    counts,blocks = revisits(c)
    ids = counts[counts.between(4,15)].index
    subcat,family = blocks
    def recipe(x):
        return lambda past,ref,gate: rerank(x,c.target,past.index,past,ref)
    variants = {'subcategory':recipe(subcat.loc[ids]),'family':recipe(family.loc[ids]),
                'both':recipe(subcat.loc[ids].join(family))}
    evaluate(c,variants,'family_revisits',gates,control)


if __name__=='__main__':
    run()
