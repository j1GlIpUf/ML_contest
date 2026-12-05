"""Transfer the short-history date response to candidate clocks in longer histories."""
import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from scipy.special import expit, logit
from sklearn.model_selection import KFold

from research.exp_personal_gap_states import ROOT, OOF, RESULTS, score
from research.paired_validation import compare_predictions, public_sized_comparison


def candidates(c):
    items = pd.read_parquet(ROOT/'orders.parquet',columns=['customer_id','order_id','order_date','product_id'])
    items = items.join(c.scoring_date,on='customer_id')
    items['age'] = (items.scoring_date-pd.to_datetime(items.order_date)).dt.days
    items = items[items.age>=14].merge(pd.read_parquet(ROOT/'products.parquet',columns=['product_id','category']),on='product_id',validate='many_to_one')
    cnt = items.groupby(['customer_id','age','order_id','category']).size().rename('lines').reset_index()
    b = cnt.sort_values(['lines','category'],ascending=[False,True]).drop_duplicates('order_id')
    b = b.sort_values(['customer_id','age','order_id'],ascending=[True,True,False]).copy()
    b['pos'] = b.groupby('customer_id').cumcount()
    b['state'] = pd.factorize(b.category,sort=True)[0]
    g = b.groupby('customer_id')
    n = g.size().reindex(c.index)
    med = g.age.diff().groupby(b.customer_id).median().reindex(c.index)
    a = b[b.pos<10].pivot(index='customer_id',columns='pos',values='age').reindex(c.index).to_numpy()
    cat = b[b.pos<10].pivot(index='customer_id',columns='pos',values='state').reindex(c.index).to_numpy()
    due = {}
    for j in range(5):
        for width in (1,2,3,4):
            pace = (a[:,j+width]-a[:,j])/width
            for k in range(3):
                due[f'gap{j}_width{width}_anchor{k}'] = pace-a[:,k]
    for k in range(5):
        due[f'median_at{k}'] = med-a[:,k]
    # Retrieve the latest earlier receipt with the same department or pair
    # of departments, then transfer its observed one- or two-step continuation.
    for depth in (1,2,3):
        for k in (0,1,2):
            match = np.ones((len(c),7-depth-k),dtype=bool)
            for i in range(depth):
                lhs = cat[:,k+i,None]
                match &= cat[:,k+i+1:k+i+1+match.shape[1]]==lhs
            pos = k+1+match.argmax(axis=1)
            rows = np.arange(len(c))
            for steps in (1,2):
                eligible = match.any(axis=1)&(pos>=steps)
                distance = a[rows,pos]-a[rows,np.maximum(0,pos-steps)]
                due[f'match{depth}_at{k}_advance{steps}'] = np.where(eligible,distance-a[:,k],np.nan)
    basic = pd.DataFrame({'n':n,'median':med,'simple_due':med-a[:,0],
                         'categories':g.state.nunique().reindex(c.index)},index=c.index)
    for k in range(5):
        basic[f'age{k}'] = a[:,k]
        basic[f'same{k}'] = cat[:,k]==cat[:,0]
    return basic,pd.DataFrame(due,index=c.index)


def response(basic, labels, fit_ids, query_dates):
    fit = basic.loc[fit_ids]
    fit = fit[fit.n.between(2,3)]
    # Learn the response curve only on short histories in the fit customers.
    grid = np.rint(fit.simple_due.clip(-150,240)).to_numpy(dtype=int)+150
    successes = np.bincount(grid,weights=labels.loc[fit.index],minlength=391)
    counts = np.bincount(grid,minlength=391)
    rate = (gaussian_filter1d(successes,4)+1.5)/(gaussian_filter1d(counts.astype(float),4)+5)
    q = query_dates.to_numpy(copy=True)
    indices = np.rint(np.nan_to_num(q).clip(-150,240)).astype(int)+150
    return pd.DataFrame(np.where(np.isfinite(q),rate[indices],np.nan),index=query_dates.index,columns=query_dates.columns)


def run():
    c = pd.concat([pd.read_csv(ROOT/f,parse_dates=['scoring_date']) for f in ('train.csv','test.csv')]).set_index('customer_id')
    basic, dates = candidates(c)
    jan = [pd.read_parquet(OOF/f'january_fold_{i}.parquet').quarters for i in range(5)]
    later = [pd.read_parquet(OOF/f'tail_predictions_{m}.parquet').lightgbm_plain_half for m in (2,3,4)]
    prior = pd.concat(jan+later).reindex(c.index)
    assert c.index.is_unique and prior.notna().all()
    rows = []
    for m in (2,3,4):
        if m==4 and not promote:
            break
        fit = c.index[c.scoring_date.dt.month<m]
        hold = c.index[c.scoring_date.dt.month==m]
        pieces = [response(basic,c.target,fit[tr],dates.loc[fit[va]]) for tr,va in KFold(4,shuffle=True,random_state=411).split(fit)]
        pieces.append(response(basic,c.target,fit,dates.loc[hold]))
        mapped = pd.concat(pieces)
        variants = {'ages':basic,'positions':basic.join(mapped.filter(regex='^(gap|median)')),
                    'matched':basic.join(mapped.filter(regex='^(match|median)'))}
        for name,x in variants.items():
            if m==4 and name!=winner:
                continue
            train = lgb.Dataset(x.loc[fit],label=c.target.loc[fit],init_score=logit(prior.loc[fit].clip(.001,.999)))
            model = lgb.train(dict(objective='binary',verbosity=-1,num_threads=4,num_leaves=8,
                                   learning_rate=.035,min_data_in_leaf=120,lambda_l2=24,seed=216),
                              train,num_boost_round=70)
            base = prior.loc[hold]
            pred = expit(logit(base.clip(.001,.999))+.65*model.predict(x.loc[hold],raw_score=True,num_threads=4))
            if m==4:
                sample = pd.read_csv(ROOT/'sample_submission.csv')[['customer_id']]
                sample['score'] = sample.customer_id.map(pred)
                assert sample.score.between(0,1).all() and sample.customer_id.is_unique and set(sample.customer_id)==set(pred.index)
                sample.to_csv(RESULTS/'projected_receipts_kaggle.csv',index=False)
                break
            y = c.target.loc[hold]
            ap,buyers = score(y,pred)
            lo,hi = compare_predictions(y,base,pred,repetitions=600)
            stats = public_sized_comparison(y,base,pred,repetitions=600)
            rows.append(dict(month=m,variant=name,ap20=ap,buyers_top5000=buyers,delta_vs_tail=ap-score(y,base)[0],
                             ci_low=lo,ci_high=hi,subset_win_rate=stats['fraction_improved']))
        if m==2:
            winner = max(rows,key=lambda r:r['ap20'])['variant']
        if m==3:
            promote = all(r['ap20']>{2:.7789071,3:.7852502}[r['month']]+.001 and r['subset_win_rate']>=.70
                          for r in rows if r['variant']==winner)
    report = pd.DataFrame(rows)
    report.to_csv(RESULTS/'projected_receipts.csv',index=False)
    print(report.to_string(index=False))


if __name__ == '__main__':
    run()
