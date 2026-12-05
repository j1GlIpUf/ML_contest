"""Recover the price-unit lattice and compare implied list prices with historical tickets."""
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.signal import find_peaks
from scipy.special import expit, logit
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

from research.exp_family_revisits import benchmark, evaluate
from research.exp_personal_gap_states import ROOT, OOF
from research.exp_phrase_gate import load_cohorts


def price_unit(prices):
    values = np.asarray(prices)
    values = values[(values>0)&(values<200)]
    # At four decimal places this histogram has a Nyquist frequency of 5000.
    # Choose the first strong harmonic, then refine within one Fourier bin.
    bins = np.rint(values*10000).astype(int).clip(0,1999999)
    spectrum = np.abs(np.fft.rfft(np.bincount(bins,minlength=2000000)))
    peaks = find_peaks(spectrum[200:32001])[0]+200
    strong = peaks[spectrum[peaks] >= .85*spectrum[peaks].max()]
    frequency = strong.min()/200
    def objective(f):
        return -np.cos(2*np.pi*f*values).mean()
    return minimize_scalar(objective,bounds=(frequency-.005,frequency+.005),
                           method='bounded',options={'xatol':1e-8}).x


def encode(ref,q):
    unit = price_unit(ref.paid_price)
    regular = ref[(ref.discount_percent==0)&(ref.loyalty_percent==0)&(ref.paid_price>0)].copy()
    regular['ticket'] = np.rint(regular.paid_price*unit)
    ending = np.bincount((regular.ticket%100).astype(int),minlength=100)+1.
    # A discount can be rounded to the nearest unit; allow one adjacent ending.
    ending = (ending+.25*np.roll(ending,1)+.25*np.roll(ending,-1))/(1.5*ending.sum())
    q = q.sort_values('date').copy()
    paid = np.rint(unit*q.paid_price.to_numpy())
    d = q.discount_percent.to_numpy()/100
    l = q.loyalty_percent.to_numpy()/100
    factors = np.stack([np.ones(len(q)),1-d,1-l,(1-d)*(1-l)])
    implied = np.rint(paid/factors.clip(.01))
    plausibility = np.log(ending[(implied%100).astype(int)])
    q['price_tag'] = plausibility[0]
    q['price_promo_gain'] = np.max(plausibility[1:],axis=0)-plausibility[0]
    q['price_both_gain'] = plausibility[3]-np.maximum(plausibility[1],plausibility[2])
    q['price_paid99'] = paid%100==99
    q['price_catalog99'] = (implied[3]%100==99)&(d+l>0)
    # Median across other customers paying undiscounted prices on the same day.
    # Strictly earlier days are eligible as reference tickets for this SKU.
    tags = regular.groupby(['product_id','date']).ticket.median().reset_index().sort_values('date')
    historical = pd.merge_asof(q[['date','product_id']],tags,on='date',by='product_id',
                               allow_exact_matches=False,tolerance=pd.Timedelta(days=365))
    earlier = historical.ticket.to_numpy()
    errors = abs(np.log1p(implied)-np.log1p(earlier))
    available = np.isfinite(earlier)
    q['sku_support'] = available
    q['sku_actual_reduction'] = np.where(available,1-(paid+1)/(earlier+1),np.nan).clip(-1,1)
    q['sku_excess_reduction'] = q.sku_actual_reduction-(1-factors[3])
    q['sku_paid_match'] = np.where(available,errors[0]<.02,np.nan)
    q['sku_net_match'] = np.where(available,errors[3]<.02,np.nan)
    q['sku_gain'] = (errors[0]-errors[3]).clip(-1,1)
    q['raw_price'] = np.log1p(paid)
    q['raw_discount'] = d
    q['raw_loyalty'] = l
    cols = q.filter(regex='^(price_|sku_|raw_)').columns.tolist()
    b = q.groupby(['customer_id','date','order_id'])[cols].mean().reset_index().sort_values(['customer_id','date','order_id'])
    g = b.groupby('customer_id')
    avg = g[cols].mean()
    latest = g.tail(1).set_index('customer_id')[cols]
    recent = g.tail(3).groupby('customer_id')[cols].mean()
    return avg.join(latest.add_suffix('_last')).join((recent-avg).add_suffix('_change')).fillna(0), unit, available.mean()


def calibrated(x,c,earlier):
    def predict(past,control,gate):
        fit = past.index
        base = earlier.loc[fit]
        scaler = StandardScaler().fit(x.loc[fit])
        design = np.clip(scaler.transform(x.loc[fit]),-4,4)
        variance = (base*(1-base)).clip(lower=.035)
        mdl=Ridge(alpha=150).fit(design,(c.target.loc[fit]-base)/variance,
                                 sample_weight=variance*(.3+.7*expit((base-.55)*12)))
        delta=mdl.predict(np.clip(scaler.transform(x.loc[control.index]),-4,4))
        return expit(logit(control.clip(.001,.999))+.35*delta)
    return predict


def run():
    c=load_cohorts()
    gates,controls=benchmark(c)
    jan=pd.concat([pd.read_parquet(OOF/f'january_fold_{i}.parquet').quarters for i in range(5)])
    past=pd.concat([jan,controls[2],controls[3]])
    raw=pd.read_parquet(ROOT/'orders.parquet').join(c.scoring_date,on='customer_id')
    raw['date']=pd.to_datetime(raw.order_date)
    raw=raw[(raw.scoring_date-raw.date).dt.days>=14]
    parts=[]
    ids=jan.index
    splits=[(ids[a],ids[b]) for a,b in KFold(4,shuffle=True,random_state=940).split(ids)]
    month=c.scoring_date.dt.month
    splits.extend((c.index[month<m],c.index[month==m]) for m in (2,3,4))
    for fit,hold in splits:
        features,unit,support=encode(raw[raw.customer_id.isin(fit)],raw[raw.customer_id.isin(hold)])
        parts.append(features)
    x=pd.concat(parts,verify_integrity=True).loc[c.index]
    raw_cols=x.filter(regex='^raw_')
    views={'raw':raw_cols,'ticket':x.filter(regex='^(raw_|price_)'),'sku':x.filter(regex='^(raw_|sku_)'),'all':x}
    print('April reference scale and SKU coverage',round(unit,6),round(support,4))
    evaluate(c,{name:calibrated(frame,c,past) for name,frame in views.items()},'price_lattice',gates,controls)


if __name__=='__main__':
    run()
