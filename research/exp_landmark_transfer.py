"""Train on historical risk sets matched by elapsed time since last receipt."""
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from lightgbm import LGBMClassifier
import lightgbm as lgb

from research.exp_lambda_ap import CACHE, ROOT, RESULTS, current_score, save_submission
from research.paired_validation import public_sized_comparison
from research.rerank import compare

PARAMS = dict(learning_rate=.05, num_leaves=16, min_child_samples=70,
              reg_lambda=6, colsample_bytree=.8, n_jobs=4, verbosity=-1, random_state=210)


def receipts(c):
    keys = ['customer_id','order_date','order_id']
    items = pd.read_parquet(ROOT/'orders.parquet').join(c.scoring_date,on='customer_id')
    items['order_date'] = pd.to_datetime(items.order_date)
    items = items[(items.scoring_date-items.order_date).dt.days>=14]
    items = items.merge(pd.read_parquet(ROOT/'products.parquet',columns=['category','product_id']),on='product_id')
    totals = items.groupby(keys).agg(lines=('paid_price','size'),spend=('paid_price','sum'),
                                      loyalty=('loyalty_percent','mean'),discount=('discount_percent','mean'))
    count = items.groupby(keys+['category']).size().rename('qty').reset_index()
    cat = count.sort_values(['qty','category'],ascending=[False,True]).drop_duplicates(keys).set_index(keys).category
    b = totals.join(cat).reset_index()
    b['category'] = pd.factorize(b.category,sort=True)[0]
    b['day'] = (b.order_date-pd.Timestamp('2019-01-01')).dt.days
    b['age'] = (b.customer_id.map(c.scoring_date)-b.order_date).dt.days
    b = b.sort_values(keys).reset_index(drop=True)
    return b


def make_tables(b):
    g = b.groupby('customer_id',sort=False)
    personal_cat = b.groupby(['customer_id','category'],sort=False)
    a = b[['lines','spend','loyalty','discount','category']].copy()
    a['n_orders'] = g.cumcount()+1
    a['lifetime'] = b.day-g.day.transform('first')
    a['average_gap'] = a.lifetime/(a.n_orders-1).replace(0,np.nan)
    a['category_share'] = (personal_cat.cumcount()+1)/a.n_orders
    a['category_gap'] = personal_cat.day.diff()
    b['gap'] = g.day.diff()
    for key in ['gap','lines','loyalty','discount','spend']:
        a[key+'_mean'] = g[key].cumsum()/a.n_orders
    a['median_gap'] = g.gap.expanding().median().droplevel(0).reindex(b.index)
    a['usual_category_gap'] = a.category_gap.groupby([b.customer_id,b.category]).expanding().median().droplevel([0,1]).reindex(b.index)
    for j in (1,2,3,5,8):
        a[f'span{j}'] = b.day-g.day.shift(j)
        a[f'cat{j}'] = g.category.shift(j)
    # Map a date to the first purchase on or after it within the same history.
    stride = int(b.day.max()-b.day.min())+1000
    packed = b.customer_id.to_numpy(dtype='int64')*stride+b.day.to_numpy()
    end = (g.day.shift(-1)-b.day).fillna(np.inf).to_numpy()
    latest = ~b.customer_id.duplicated(keep='last')
    def view(rows,wait):
        frame = a.loc[rows].copy()
        frame['inactivity'] = wait
        for key in ['median_gap','average_gap','category_gap','usual_category_gap']:
            frame[key+'_due'] = frame[key]-wait
        phase = 2*np.pi*(b.day.to_numpy()[rows]+wait)/365.25
        frame['season_cos'] = np.cos(phase)
        frame['season_sin'] = np.sin(phase)
        frame.index = b.customer_id.to_numpy()[rows]
        return frame.astype('float32')
    live_rows = np.flatnonzero(latest)
    live = view(live_rows,b.age.to_numpy()[live_rows])
    pieces = []
    rng = np.random.default_rng(413)
    for left,right in [(14,22),(22,36),(36,64),(64,109),(109,181),(181,300),(300,450)]:
        wait = rng.integers(left,right,len(b))
        # Last known purchase is indeed the latest on the synthetic as-of date.
        # Its entire 90-day evaluation window ends before the true blind interval.
        rows = np.flatnonzero((end>wait-14)&(b.age.to_numpy()>=wait+90+14))
        d = packed[rows]+wait[rows]
        found = np.searchsorted(packed,d)
        inside = found<len(packed)
        y = np.zeros(len(rows),dtype='int8')
        y[inside] = packed[found[inside]]<d[inside]+90
        frame = view(rows,wait[rows])
        frame['outcome'] = y
        pieces.append(frame)
    return live,pd.concat(pieces)


def run():
    cohort = pd.read_parquet(CACHE/'cohorts.parquet')
    live, history = make_tables(receipts(cohort))
    rows = []
    for m in [2,3,4]:
        fit = cohort.index[cohort.scoring_date.dt.month<m]
        ids = cohort.index[cohort.scoring_date.dt.month==m]
        control = current_score(cohort,m,fit,ids)
        historical = history[history.index.isin(fit)]
        # Use different customers for fitting the auxiliary model and producing
        # its training offsets. Keep the same partition regardless of labels.
        idx = np.random.default_rng(97).permutation(fit)
        split = np.array_split(idx,3)
        offsets = pd.Series(index=fit,dtype=float)
        query = []
        for valid in split:
            source = historical[~historical.index.isin(valid)]
            teacher = LGBMClassifier(n_estimators=160,**PARAMS)
            teacher.fit(source[live.columns],source.outcome)
            offsets.loc[valid] = teacher.predict_proba(live.loc[valid])[:,1]
            query.append(teacher.predict_proba(live.loc[ids])[:,1])
        forecast = np.mean(query,axis=0)
        cols = pd.read_csv(RESULTS/f'tail_selected_{m}.csv').feature.tolist()
        core = pd.concat([pd.read_parquet(CACHE/f'features_{i}.parquet',columns=cols) for i in range(1,m+1)])
        base_params = dict(objective='binary',num_threads=4,num_leaves=15,min_data_in_leaf=55,
                           learning_rate=.04,feature_fraction=.5,lambda_l2=8,verbosity=-1,seed=26)
        for variant in ('as_feature','as_offset'):
            if m==4 and variant!=best['variant']:
                continue
            matrix = core.copy()
            matrix['historical_return'] = pd.concat([offsets,pd.Series(forecast,index=ids)])
            start = logit(offsets.clip(.001,.999)) if variant=='as_offset' else None
            model = lgb.train(base_params,lgb.Dataset(matrix.loc[fit],label=cohort.target.loc[fit],init_score=start),num_boost_round=240)
            raw = model.predict(matrix.loc[ids],raw_score=True,num_threads=4)
            if variant=='as_offset':
                raw += logit(forecast.clip(.001,.999))
            for w in (.15,.35):
                score = (1-w)*control+w*expit(raw)
                if m<4:
                    labels = cohort.target.loc[ids].astype(int)
                    sim = public_sized_comparison(labels,control,score,repetitions=500)
                    rows.append(dict(month=m,variant=variant,weight=w,history_rows=len(historical),
                                     public_win=sim['fraction_improved'],**compare(labels,score,control,live.n_orders)))
                elif w==best['weight']:
                    save_submission(score,'landmark_transfer')
        if m<4:
            pd.DataFrame(rows).to_csv(RESULTS/'landmark_transfer.csv',index=False)
        if m==2:
            best=max(rows,key=lambda r:r['ap20'])
        if m==3:
            check=next(r for r in rows if r['month']==3 and r['variant']==best['variant'] and r['weight']==best['weight'])
            if best['ap20']<.7799071 or check['ap20']<.7862502 or min(best['public_win'],check['public_win'])<.70:
                break


if __name__=='__main__':
    run()
