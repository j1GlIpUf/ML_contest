"""Recalculate personal clocks after deleting one historical order at a time."""
import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.special import expit, logit

from research.exp_lambda_ap import CACHE, ROOT, RESULTS, WORK, current_score, save_submission
from research.rerank import compare


def features(cohort):
    dest = WORK/'fragile_history.parquet'
    if dest.exists():
        return pd.read_parquet(dest)
    items = pd.read_parquet(ROOT/'orders.parquet').join(cohort.scoring_date,on='customer_id')
    items = items.merge(pd.read_parquet(ROOT/'products.parquet',columns=['product_id','category']),on='product_id')
    items['age'] = (items.scoring_date-pd.to_datetime(items.order_date)).dt.days
    keys = ['customer_id','age','order_id']
    count = items[items.age>=14].groupby(keys+['category']).size().rename('lines').reset_index()
    b = count.sort_values(['lines','category'],ascending=[False,True]).drop_duplicates(keys)
    b = b.sort_values(keys,ascending=[True,True,False])
    b['cat'] = pd.factorize(b.category)[0]
    g = b.groupby('customer_id')
    b['j'] = g.cumcount()
    ages = b.pivot(index='customer_id',columns='j',values='age')
    cats = b.pivot(index='customer_id',columns='j',values='cat')
    blocks = []
    for length, size in g.size().groupby(g.size()):
        if length<3:
            continue
        # Each deletion is compared with the intact history of the same customer.
        base = np.arange(length)
        keep = np.array([base[base!=k] for k in base])
        for start in range(0,len(size),300):
            ids = size.index[start:start+300]
            a = ages.loc[ids].iloc[:,:length].to_numpy()
            c = cats.loc[ids].iloc[:,:length].to_numpy()
            raw = diagnostics(a[:,None,:],c[:,None,:])
            deleted = diagnostics(a[:,keep],c[:,keep])
            record = {}
            for key,d in deleted.items():
                reference = raw[key]
                diff = d-reference
                record[key+'_intact'] = reference[:,0]
                record[key+'_mean_shift'] = diff.mean(axis=1)
                record[key+'_min_shift'] = diff.min(axis=1)
                record[key+'_max_shift'] = diff.max(axis=1)
                record[key+'_sd'] = d.std(axis=1)
                record[key+'_last_shift'] = diff[:,0]
                record[key+'_recent_shift'] = diff[:,:3].mean(axis=1)
            blocks.append(pd.DataFrame(record,index=ids))
    result = pd.concat(blocks).astype('float32').reindex(cohort.index)
    result.to_parquet(dest)
    return result


def diagnostics(age,cat):
    gap = np.diff(age,axis=-1)
    period = np.median(gap,axis=-1)
    recent = age[:,:,0]
    center = lambda due: np.exp(-.5*((due-45)/24)**2)
    last = cat==cat[:,:,:1]
    pure = np.all(last,axis=-1)
    idx = np.arange(age.shape[-1])
    reverse_pair = (cat[:,:,1:]==cat[:,:,:1]) & (cat[:,:,:-1]==cat[:,:,1:2])
    # The past successor of the last observed category has a known date.
    successor = np.min(np.where(last[:,:,1:],age[:,:,:-1],np.inf),axis=-1)
    pair_age = np.min(np.where(reverse_pair,age[:,:,:-1],np.inf),axis=-1)
    same_index = np.where(last & (idx>0),age,np.inf).min(axis=-1)
    due = period-recent
    return dict(regular=center(due), homogeneous=pure.astype(float), phase=pure*center(due),
                last_cat=center(period-same_index), pair=center(period-pair_age),
                successor=center(period-successor), recency=np.log1p(recent),
                dispersion=np.log1p(np.median(abs(gap-period[:,:,None]),axis=-1)))


def run(ablate=False):
    WORK.mkdir(exist_ok=True,parents=True)
    cohort = pd.read_parquet(CACHE/'cohorts.parquet')
    extra = features(cohort)
    jan = [pd.read_parquet(ROOT/f'research/oof/january_fold_{i}.parquet').quarters for i in range(5)]
    quarters = pd.concat(jan+[pd.read_parquet(ROOT/f'research/oof/scores_{m}.parquet').quarters for m in (2,3)])
    results = []
    name = "fragile_ablation" if ablate else "fragile_history"
    for m in (2,3,4):
        fit = cohort.index[cohort.scoring_date.dt.month<m]
        ids = cohort.index[cohort.scoring_date.dt.month==m]
        control = current_score(cohort,m,fit,ids)
        cols = pd.read_csv(RESULTS/f'tail_selected_{m}.csv').feature.tolist()
        core = pd.concat([pd.read_parquet(CACHE/f'features_{i}.parquet',columns=cols) for i in range(1,m+1)])
        n = pd.read_parquet(CACHE/f'features_{m}.parquet',columns=['n_orders']).n_orders
        variants = {'core':core,'fragility':extra,'combined':core.join(extra)}
        if ablate:
            intact = extra.columns.str.endswith('_intact')
            variants = {'intact':core.join(extra.loc[:,intact]), 'deletions':core.join(extra.loc[:,~intact])}
        for variant,x in variants.items():
            if m==4 and variant!=best['variant']:
                continue
            params = dict(objective='binary',verbosity=-1,num_threads=4,num_leaves=9,min_data_in_leaf=100,
                          learning_rate=.035,feature_fraction=.55,lambda_l2=18,seed=115)
            model = lgb.train(params,lgb.Dataset(x.loc[fit],label=cohort.target.loc[fit],
                                  init_score=logit(quarters.loc[fit].clip(.001,.999))),num_boost_round=35)
            delta = model.predict(x.loc[ids],raw_score=True,num_threads=4)
            candidate = expit(logit(control.clip(.001,.999))+.7*delta)
            if m<4:
                results.append(dict(month=m,variant=variant,**compare(cohort.target.loc[ids].astype(int),candidate,control,n)))
                candidate.rename('score').to_frame().to_parquet(WORK/f'fragility_{variant}_{m}.parquet')
            else:
                save_submission(candidate,'fragile_history')
        if m<4:
            pd.DataFrame(results).to_csv(RESULTS/f'{name}.csv',index=False)
        if m==2:
            best=max(results,key=lambda r:r['ap20'])
        if m==3:
            march=next(r for r in results if r['month']==3 and r['variant']==best['variant'])
            if ablate or best['variant']=='core' or best['ap20']<=.7792258724850396 or march['ap20']<=.7856806473454622:
                break


if __name__=='__main__':
    run()
