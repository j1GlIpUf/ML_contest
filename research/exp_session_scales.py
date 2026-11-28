"""Test sensitivity of repeat-purchase clocks to the duration of a shopping session."""
import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.special import expit, logit

from research.exp_fragile_history import features
from research.exp_lambda_ap import CACHE, ROOT, RESULTS, WORK, current_score, save_submission
from research.rerank import compare


def session_features(c):
    raw = pd.read_parquet(ROOT/'orders.parquet',columns=['customer_id','order_date','order_id','paid_price'])
    raw = raw.join(c.scoring_date,on='customer_id')
    raw['age'] = (raw.scoring_date-pd.to_datetime(raw.order_date)).dt.days
    days = raw[raw.age>=14].groupby(['customer_id','age']).agg(
        receipts=('order_id','nunique'),amount=('paid_price','sum')).reset_index()
    days = days.sort_values(['customer_id','age'],ascending=[True,False])
    g = days.groupby('customer_id')
    gaps = -g.age.diff()
    layers = []
    for threshold in [0,2,5,10,21,42]:
        days['session'] = (gaps.isna() | gaps.gt(threshold)).groupby(days.customer_id).cumsum()
        sessions = days.groupby(['customer_id','session']).agg(
            start=('age','max'),end=('age','min'),amount=('amount','sum'),orders=('receipts','sum')).reset_index()
        h = sessions.groupby('customer_id')
        interval = -h.start.diff()
        sessions['period'] = interval
        sessions['idle'] = h.end.shift()-sessions.start
        x = h.agg(start=('start','last'),end=('end','last'),n=('session','size'),typical=('period','median'),
                  wait=('idle','median'),orders=('orders','last'),amount=('amount','last'))
        time = x.typical-x.start
        x['start_mass'] = np.exp(-.5*((time-45)/24)**2)
        x['end_mass'] = np.exp(-.5*((x.wait-x.end-45)/24)**2)
        x['width'] = x.start-x.end
        x['share'] = x.n/g.size()
        x['amount_ratio'] = (1+x.amount)/(1+h.amount.median())
        x['insufficient'] = x.n.lt(2).astype(float)
        layers.append(x[['start_mass','end_mass','width','share','amount_ratio','insufficient']])
    out = pd.concat([x.add_prefix(f'session_scale_{i}_') for i,x in enumerate(layers)],axis=1)
    for name in ['start_mass','end_mass','amount_ratio']:
        z = pd.concat([x[name] for x in layers],axis=1)
        out['scale_spread_'+name] = z.max(axis=1)-z.min(axis=1)
        out['scale_mean_'+name] = z.mean(axis=1)
    return out.astype('float32')


def run():
    WORK.mkdir(exist_ok=True,parents=True)
    c = pd.read_parquet(CACHE/'cohorts.parquet')
    sessions = session_features(c)
    deleted = features(c)
    jan = [pd.read_parquet(ROOT/f'research/oof/january_fold_{i}.parquet').quarters for i in range(5)]
    prior = pd.concat(jan+[pd.read_parquet(ROOT/f'research/oof/scores_{m}.parquet').quarters for m in (2,3)])
    rows = []
    for m in (2,3,4):
        fit = c.index[c.scoring_date.dt.month<m]
        ids = c.index[c.scoring_date.dt.month==m]
        gate = current_score(c,m,fit,ids)
        cols = pd.read_csv(RESULTS/f'tail_selected_{m}.csv').feature.tolist()
        core = pd.concat([pd.read_parquet(CACHE/f'features_{i}.parquet',columns=cols) for i in range(1,m+1)])
        if m==4:
            prev = pd.read_csv(RESULTS/'fragile_history_kaggle.csv').set_index('customer_id').score.loc[ids]
        else:
            prev = pd.read_parquet(WORK/f'fragility_combined_{m}.parquet').score.loc[ids]
        orders = pd.read_parquet(CACHE/f'features_{m}.parquet',columns=['n_orders']).n_orders
        for variant,x in [('sessions',sessions),('all',core.join(deleted).join(sessions))]:
            if m==4 and variant!=best['variant']:
                continue
            model = lgb.train(dict(objective='binary',verbosity=-1,num_threads=4,num_leaves=9,min_data_in_leaf=100,
                              learning_rate=.035,feature_fraction=.55,lambda_l2=18,seed=115),
                              lgb.Dataset(x.loc[fit],label=c.target.loc[fit],init_score=logit(prior.loc[fit].clip(.001,.999))),num_boost_round=35)
            raw = model.predict(x.loc[ids],raw_score=True,num_threads=4)
            p = .5*prev+.5*expit(logit(gate.clip(.001,.999))+.7*raw)
            if m<4:
                rows.append(dict(month=m,variant=variant,**compare(c.target.loc[ids].astype(int),p,prev,orders)))
                p.rename('score').to_frame().to_parquet(WORK/f'scales_{variant}_{m}.parquet')
            else:
                save_submission(p,'session_scales')
        if m<4:
            pd.DataFrame(rows).to_csv(RESULTS/'session_scales.csv',index=False)
        if m==2:
            best=max(rows,key=lambda r:r['ap20'])
        if m==3:
            check=next(r for r in rows if r['month']==3 and r['variant']==best['variant'])
            if best['ap20']<=.7793466600259571 or check['ap20']<=.7859863681273977:
                break


if __name__=='__main__':
    run()
