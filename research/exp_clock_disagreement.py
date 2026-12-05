"""Estimate how much to trust category-clock refinements conditional on history."""
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.linear_model import Ridge

from research.exp_personal_gap_states import OOF, ROOT, RESULTS, score
from research.paired_validation import compare_predictions, public_sized_comparison


def features(c, forecasts):
    items = pd.read_parquet(ROOT/'orders.parquet',columns=['customer_id','order_id','order_date','product_id'])
    b = items.join(c.scoring_date,on='customer_id')
    b['age'] = (b.scoring_date-pd.to_datetime(b.order_date)).dt.days
    b = b[b.age>=14].merge(pd.read_parquet(ROOT/'products.parquet',columns=['product_id','category']),on='product_id',validate='many_to_one')
    counts = b.groupby(['customer_id','order_id','age','category']).size().rename('lines').reset_index()
    orders = counts.sort_values(['lines','category'],ascending=[False,True]).drop_duplicates('order_id')
    orders = orders.sort_values(['customer_id','age','order_id'],ascending=[True,False,True])
    g = orders.groupby('customer_id')
    n = g.size().reindex(c.index)
    pairs = orders.groupby(['customer_id','category']).size()
    purity = pairs.groupby(level=0).max()/n
    gap = -g.age.diff()
    due = gap.groupby(orders.customer_id).median()-g.age.min()
    contexts = pd.DataFrame(dict(short=n.le(3),medium=n.between(4,12),long=n.gt(12),
                           mixed=(1-purity)*2,center=np.exp(-.5*((due-45)/25)**2),
                           high=expit((forecasts.quarters-.65)*12)),index=c.index).fillna(0)
    # Keep the direction of the forecast change when progressively switching
    # feature families. Absolute disagreement measures instability separately.
    odds = logit(forecasts.clip(.005,.995))
    changes = pd.DataFrame({a+'_'+b: odds[b]-odds[a] for a,b in [
        ('regional','motifs'),('motifs','context'),('context','quarters'),('context','phase')]})
    offsets = changes.join(changes.abs().add_suffix('_magnitude'))
    interactions = pd.concat([changes.mul(z,axis=0).add_suffix('_'+key) for key,z in contexts.items()],axis=1)
    return {'deltas':offsets,'by_history':offsets.join(interactions)}


def run():
    c = pd.concat([pd.read_csv(ROOT/f,parse_dates=['scoring_date']) for f in ('train.csv','test.csv')]).set_index('customer_id')
    cols = ['quarters','motifs','context','regional','phase']
    forecasts = pd.concat([*[pd.read_parquet(OOF/f'january_fold_{i}.parquet',columns=cols) for i in range(5)],
                           *[pd.read_parquet(OOF/f'scores_{m}.parquet',columns=cols) for m in (2,3,4)]]).reindex(c.index)
    assert forecasts.notna().all().all() and c.index.is_unique
    blocks = features(c, forecasts)
    later = [pd.read_parquet(OOF/f'tail_predictions_{m}.parquet').lightgbm_plain_half for m in (2,3,4)]
    base = pd.concat([forecasts.quarters[c.scoring_date.dt.month==1],*later]).reindex(c.index)
    assert base.notna().all()
    rows = []
    for m in (2,3,4):
        fit = c.scoring_date.dt.month<m
        query = c.scoring_date.dt.month==m
        p = base[fit]
        var = (p*(1-p)).clip(lower=.02)
        for name,x in blocks.items():
            if m==4 and (not promote or name!=winner):
                continue
            reg = Ridge(alpha=18).fit(x.loc[fit],(c.target[fit]-p)/var,
                                      sample_weight=var*(.20+.80*expit((p-.56)*12)))
            pred = expit(logit(base[query].clip(.001,.999))+.65*reg.predict(x.loc[query]))
            if m==4:
                sample = pd.read_csv(ROOT/'sample_submission.csv')[['customer_id']]
                sample['score'] = sample.customer_id.map(pred)
                assert sample.score.between(0,1).all() and sample.customer_id.is_unique and set(sample.customer_id)==set(pred.index)
                sample.to_csv(RESULTS/'clock_disagreement_kaggle.csv',index=False)
                continue
            ref,y = base[query],c.target[query]
            ap,buyers = score(y,pred)
            lo,hi = compare_predictions(y,ref,pred,repetitions=600)
            stats = public_sized_comparison(y,ref,pred,repetitions=600)
            rows.append(dict(month=m,variant=name,ap20=ap,buyers_top5000=buyers,delta_vs_tail=ap-score(y,ref)[0],
                             ci_low=lo,ci_high=hi,subset_win_rate=stats['fraction_improved']))
        if m==2:
            winner = max(rows,key=lambda r:r['ap20'])['variant']
        if m==3:
            promote = all(r['ap20']>{2:.7789071,3:.7852502}[r['month']]+.001 and r['subset_win_rate']>=.70
                          for r in rows if r['variant']==winner)
    report = pd.DataFrame(rows)
    report.to_csv(RESULTS/'clock_disagreement.csv',index=False)
    print(report.to_string(index=False))


if __name__ == '__main__':
    run()
