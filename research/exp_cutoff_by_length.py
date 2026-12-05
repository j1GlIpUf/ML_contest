"""Measure the AP ceiling if only one history-length group at ranks 1501–7500 changes."""
import numpy as np
import pandas as pd

from research.exp_personal_gap_states import ROOT, OOF, RESULTS, score


def run():
    c = pd.read_csv(ROOT/'train.csv',parse_dates=['scoring_date']).set_index('customer_id')
    b = pd.read_parquet(ROOT/'orders.parquet',columns=['customer_id','order_id','order_date'])
    b = b.join(c.scoring_date,on='customer_id')
    valid = (b.scoring_date-pd.to_datetime(b.order_date)).dt.days>=14
    counts = b[valid].groupby('customer_id').order_id.nunique()
    report = []
    for m in (2,3):
        s = pd.read_parquet(OOF/f'tail_predictions_{m}.parquet').lightgbm_plain_half.sort_values(ascending=False,kind='stable')
        y = c.target.loc[s.index].to_numpy()
        n = counts.loc[s.index].to_numpy()
        pos = np.arange(len(s))
        base,buyers = score(y,-pos)
        for label, group in [('2–3',(n>=2)&(n<=3)),('4–6',(n>=4)&(n<=6)),('7–15',(n>=7)&(n<=15)),
                             ('16+',n>=16),('4–15',(n>=4)&(n<=15)),('all',np.ones(len(n),dtype=bool))]:
            selected = group & (pos>=1500) & (pos<7500)
            ideal = y.copy()
            ideal[selected] = np.sort(y[selected])[::-1]
            ap,best_buyers = score(ideal,-pos)
            report.append(dict(month=m,orders=label,ap20=base,buyers=buyers,oracle_ap20=ap,
                               oracle_buyers=best_buyers,oracle_gain=ap-base,eligible=selected.sum(),
                               false_in_top=((y==0)&selected&(pos<5000)).sum(),
                               missed_below=((y==1)&selected&(pos>=5000)).sum()))
    df = pd.DataFrame(report)
    df.to_csv(RESULTS/'cutoff_by_length.csv',index=False)
    print(df.pivot(index='orders',columns='month',values='oracle_ap20').round(5))


if __name__ == '__main__':
    run()
