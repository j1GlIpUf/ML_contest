"""Estimate subcategory return risks including customers who never visibly return."""
import numpy as np
import pandas as pd
import lightgbm as lgb
from scipy.special import expit, logit

from research.exp_aligned_offset import january_prior
from research.exp_lambda_ap import CACHE, ROOT, RESULTS, WORK, current_score, save_submission
from research.paired_validation import public_sized_comparison
from research.rerank import compare

MAX_DAY = 930


def spells(cohort, field):
    items = pd.read_parquet(ROOT/'orders.parquet').merge(
        pd.read_parquet(ROOT/'products.parquet',columns=['product_id','category2','gender_product']),on='product_id')
    items = items.join(cohort.scoring_date,on='customer_id')
    items['age'] = (items.scoring_date-pd.to_datetime(items.order_date)).dt.days
    items = items[items.age>=14]
    items['key'] = items.category2.fillna('Unknown')
    if field=='department_gender':
        items['key'] += '/'+items.gender_product.fillna('Unknown')
    z = items.groupby(['customer_id','key','age']).size().rename('lines').reset_index()
    z = z.sort_values(['customer_id','age'],ascending=[True,False])
    g = z.groupby(['customer_id','key'])
    younger = g.age.shift(-1)
    z['event'] = younger.notna()
    z['duration'] = np.where(z.event,z.age-younger,z.age-14).astype(int)
    z['count'] = g.cumcount()+1
    z['stratum'] = pd.factorize(z.key+'#'+np.minimum(3,z['count']).astype(str))[0]
    return z


def lookup(z, end, fit_ids, query_ids):
    ref = z[z.customer_id.isin(fit_ids)]
    query = end[end.customer_id.isin(query_ids)].copy()
    days = np.minimum(ref.duration.to_numpy(),MAX_DAY)
    codes = ref.stratum.to_numpy()*(MAX_DAY+1)+days
    width = (int(z.stratum.max())+1)*(MAX_DAY+1)
    total = np.bincount(codes,minlength=width).reshape(-1,MAX_DAY+1)
    event = np.bincount(codes[ref.event],minlength=width).reshape(-1,MAX_DAY+1)
    at_risk = total[:,::-1].cumsum(axis=1)[:,::-1]
    pooled = event.sum(axis=0)/np.maximum(1,at_risk.sum(axis=0))
    hazard = (event+80*pooled)/(at_risk+80)
    log_s = np.log1p(-hazard.clip(0,.999)).cumsum(axis=1)
    i = query.stratum.to_numpy()
    age = query.age.to_numpy()
    def survival(day):
        return log_s[i,np.minimum(day,MAX_DAY)]
    start = survival(age-14)
    blind = survival(age-1)
    finish = survival(age+89)
    query['prob'] = np.exp(blind-start)*(-np.expm1(finish-blind))
    query['blind'] = -np.expm1(blind-start)
    query['support'] = np.log1p(at_risk[i,np.minimum(age-14,MAX_DAY)])
    query['log_no'] = np.log1p(-query.prob.clip(upper=.9999))
    query['repeat'] = query.prob.where(query['count']>=2)
    g = query.groupby('customer_id')
    out = g.agg(max_prob=('prob','max'),avg_prob=('prob','mean'),repeat=('repeat','max'),
                mass=('prob','sum'),blind=('blind','max'),support=('support','mean'))
    out['independent'] = -np.expm1(g.log_no.sum())
    last = query.age.eq(g.age.transform('min'))
    out['latest'] = query.loc[last].groupby('customer_id').prob.mean()
    return out


def catalog_features(c):
    month = c.scoring_date.dt.month
    blocks = []
    for field in ('department','department_gender'):
        z = spells(c,field)
        end = z[~z.event]
        pieces = []
        jan = c.index[month==1]
        for val in np.array_split(np.random.default_rng(444).permutation(jan),3):
            pieces.append(lookup(z,end,jan.difference(val),val))
        for m in (2,3,4):
            pieces.append(lookup(z,end,c.index[month<m],c.index[month==m]))
        blocks.append(pd.concat(pieces).add_prefix(field+'_'))
    return pd.concat(blocks,axis=1)


def run():
    WORK.mkdir(exist_ok=True,parents=True)
    c = pd.read_parquet(CACHE/'cohorts.parquet')
    extra = catalog_features(c)
    prior = january_prior(c)
    rows = []
    for m in (2,3,4):
        fit = c.index[c.scoring_date.dt.month<m]
        ids = c.index[c.scoring_date.dt.month==m]
        base = current_score(c,m,fit,ids)
        cols = pd.read_csv(RESULTS/f'tail_selected_{m}.csv').feature.tolist()
        core = pd.concat([pd.read_parquet(CACHE/f'features_{i}.parquet',columns=cols) for i in range(1,m+1)])
        orders = pd.read_parquet(CACHE/f'features_{m}.parquet',columns=['n_orders']).n_orders
        for variant,x in [('survival',extra),('joint',core.join(extra))]:
            if m==4 and variant!=best['variant']:
                continue
            train = lgb.Dataset(x.loc[fit],label=c.target.loc[fit],init_score=logit(prior.loc[fit].clip(.001,.999)))
            model = lgb.train(dict(objective='binary',num_threads=4,num_leaves=9,min_data_in_leaf=100,learning_rate=.035,
                                   lambda_l2=18,feature_fraction=.55,verbosity=-1,seed=115),train,num_boost_round=55)
            p = expit(logit(base.clip(.001,.999))+.6*model.predict(x.loc[ids],raw_score=True,num_threads=4))
            if m<4:
                y = c.target.loc[ids].astype(int)
                sim = public_sized_comparison(y,base,p,repetitions=500)
                rows.append(dict(month=m,variant=variant,public_win=sim['fraction_improved'],**compare(y,p,base,orders)))
            else:
                save_submission(p,'censored_categories')
        prior = pd.concat([prior,base])
        if m<4:
            pd.DataFrame(rows).to_csv(RESULTS/'censored_categories.csv',index=False)
        if m==2:
            best=max(rows,key=lambda r:r['ap20'])
        if m==3:
            check=next(r for r in rows if r['month']==3 and r['variant']==best['variant'])
            if best['ap20']<.7799071 or check['ap20']<.7862502 or min(best['public_win'],check['public_win'])<.70:
                break


if __name__=='__main__':
    run()
