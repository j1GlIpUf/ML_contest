"""Average renewal forecasts over personal cycles allowing unobserved shopping opportunities."""
import numpy as np
import pandas as pd
from scipy.special import ndtr, softmax
from research.exp_department_exception import supported_prediction
from research.exp_elastic_histories import trial
from research.exp_personal_gap_states import ROOT
from research.exp_phrase_gate import load_cohorts


def opportunity_table(max_day, allow_skips):
    day = np.arange(max_day+1, dtype=float)
    grid = np.geomspace(12, 340, 40)
    densities, survivals, periods = [], [], []
    for period in grid:
        for attendance in ((.45,.8) if allow_skips else (1.,)):
            # Distribution for an interval between two observed purchases.
            # Truncation at 40 skipped opportunities leaves < 5e-11 mass.
            k = np.arange(1,41)[:,None]
            mass = attendance * (1-attendance)**(k-1)
            width = (3 + .14*period)*np.sqrt(k)
            survival = (mass*ndtr((k*period-(day+.5))/width)).sum(axis=0)
            survival /= survival[0]
            background = np.exp(-day/100)
            survival = .76*survival + .24*background
            density = np.r_[1, -np.diff(survival)]
            densities.append(density)
            survivals.append(survival)
            periods.append(period)
    return np.asarray(densities).T, np.asarray(survivals).T, np.array(periods)


def build(c):
    b = pd.read_parquet(ROOT / 'orders.parquet', columns=['customer_id','order_date']).drop_duplicates()
    b['age'] = (b.customer_id.map(c.scoring_date)-pd.to_datetime(b.order_date)).dt.days
    b = b[b.age >= 14].sort_values(['customer_id','age'])
    g = b.groupby('customer_id',sort=False)
    n = g.size()
    ids = n.index[n >= 4]
    b = b[b.customer_id.isin(ids)]
    g = b.groupby('customer_id',sort=False)
    gaps = g.age.diff().dropna().astype(int)
    starts = np.r_[0,(n.loc[ids].to_numpy()-1).cumsum()[:-1]]
    last = g.age.min().loc[ids].to_numpy(dtype=int)
    date = c.scoring_date.loc[ids]
    h = (date+pd.DateOffset(months=3)-date).dt.days.to_numpy()
    upper = max(int((last+h).max()), int(gaps.max()))
    frames = {}
    for name, skipped in [('one_cycle',False),('missed_cycles',True)]:
        dens, surv, periods = opportunity_table(upper, skipped)
        log_prob = np.add.reduceat(np.log(dens[gaps.to_numpy()].clip(1e-14)), starts, axis=0)
        # Histories are known through age 14. Condition explicitly on the
        # absence of a subsequent observed purchase up to that date.
        observed = surv[last-14]
        posterior = softmax(log_prob+np.log(observed.clip(1e-14)),axis=1)
        quarter = (surv[last-1]-surv[last+h-1])/observed
        blind = 1-surv[last-1]/observed
        expected = (posterior*quarter).sum(axis=1)
        avg = (posterior*np.log(periods)).sum(axis=1)
        spread = (posterior*(np.log(periods)-avg[:,None])**2).sum(axis=1)
        frames[name] = pd.DataFrame({'quarter':expected,'blind':(posterior*blind).sum(axis=1),
                                     'dispersion':spread, 'confident':expected*np.exp(-spread)},index=ids)
    frames['difference'] = frames['missed_cycles'] - frames['one_cycle']
    return ids,frames


def run():
    c = load_cohorts()
    ids,frames = build(c)
    def predict(history,ref):
        return {name:supported_prediction(c,history,ref,ids,frame,direction='signed')
                for name,frame in frames.items()}
    trial(c,predict,'skipped_cycles')


if __name__ == '__main__':
    run()
