"""Learn a smooth, local correction only where a personal median clock is supported."""
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from scipy.special import expit, logit

from research.exp_personal_gap_states import ROOT, OOF, RESULTS, score
from research.exp_projected_receipts import candidates
from research.paired_validation import compare_predictions, public_sized_comparison


def fit_curve(delta, y, prior, mask):
    # Each day borrows evidence from neighbours. The prior is the OOF odds.
    # Fisher scoring fits a penalised offset shared by histories at that day.
    ix = delta[mask]
    prior_logit = logit(prior[mask].clip(.001,.999))
    target = y[mask]
    shift = np.zeros(421)
    for _ in range(5):
        pred = expit(prior_logit+shift[ix])
        error = np.bincount(ix,weights=target-pred,minlength=len(shift))
        info = np.bincount(ix,weights=pred*(1-pred),minlength=len(shift))
        grad = gaussian_filter1d(error,5,mode='constant')
        hess = gaussian_filter1d(info,5,mode='constant')
        shift += (grad-.18*shift)/(hess+.18)
    return shift


def run():
    c = pd.concat([pd.read_csv(ROOT/f,parse_dates=['scoring_date']) for f in ('train.csv','test.csv')]).set_index('customer_id')
    b,_ = candidates(c)
    jan = [pd.read_parquet(OOF/f'january_fold_{i}.parquet').quarters for i in range(5)]
    later = [pd.read_parquet(OOF/f'tail_predictions_{m}.parquet').lightgbm_plain_half for m in (2,3,4)]
    base = pd.concat(jan+later).reindex(c.index)
    assert c.index.is_unique and base.notna().all()
    # Adjust to a common 90-day horizon; calendar quarters differ in length.
    horizon = (c.scoring_date+pd.DateOffset(months=3)-c.scoring_date).dt.days
    day = np.rint((90*b.simple_due/horizon).clip(-180,240).fillna(-180)).astype(int).to_numpy()+180
    short = b.n.between(2,3).to_numpy()
    mono = ((b.n>3)&b.categories.eq(1)).to_numpy()
    rows = []
    for m in (2,3,4):
        fit, hold = (c.scoring_date.dt.month<m).to_numpy(),(c.scoring_date.dt.month==m).to_numpy()
        if m==4 and not promote:
            break
        curve = fit_curve(day,c.target.to_numpy(),base.to_numpy(),short&fit)
        for name,mask in [('short',short),('short_or_pure',short|mono)]:
            if m==4 and name!=winner:
                continue
            ref = base[hold]
            pred = expit(logit(ref.clip(.001,.999))+.8*curve[day[hold]]*mask[hold])
            if m==4:
                sample = pd.read_csv(ROOT/'sample_submission.csv')[['customer_id']]
                sample['score'] = sample.customer_id.map(pred)
                assert sample.score.between(0,1).all() and sample.customer_id.is_unique and set(sample.customer_id)==set(pred.index)
                sample.to_csv(RESULTS/'short_clock_kaggle.csv',index=False)
                break
            y = c.target[hold]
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
    report.to_csv(RESULTS/'short_clock.csv',index=False)
    print(report.to_string(index=False))


if __name__ == '__main__':
    run()
