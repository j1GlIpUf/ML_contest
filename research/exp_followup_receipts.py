"""Re-estimate an order clock after linking very similar receipts on separate dates."""
import numpy as np
import pandas as pd
from research.exp_department_exception import receipts_by_category, supported_prediction
from research.exp_elastic_histories import trial
from research.exp_phrase_gate import load_cohorts


def features(c):
    raw = receipts_by_category(c)
    keys = ['customer_id','age','order_id']
    raw = raw.drop_duplicates(keys+['product_id'])
    def match(fields):
        family = ['customer_id',*fields]
        by_day = raw.groupby(family+['age']).paid_price.median().rename('value').reset_index()
        by_day = by_day.sort_values(family+['age'],ascending=[True]*len(family)+[False])
        g = by_day.groupby(family,sort=False)
        prev = g.value.shift()
        delay = -g.age.diff()
        by_day['similar'] = delay.between(1,30) & (np.maximum(by_day.value,prev) <= 1.25*np.minimum(by_day.value,prev))
        labels = raw[keys+fields].merge(by_day[family+['age','similar']],on=family+['age'],validate='many_to_one')
        return labels.groupby(keys).similar.mean()
    shares = pd.concat({'sku':match(['product_id']), 'family':match(['brand','category2','gender_product'])},axis=1).reset_index()
    shares = shares.sort_values(keys)
    def clock(v):
        g = v.groupby('customer_id',sort=False)
        return pd.DataFrame({'period':g.age.diff().groupby(v.customer_id).median(),'last':g.age.min(),'n':g.size()})
    whole = clock(shares)
    date = c.scoring_date.reindex(whole.index)
    horizon = (date+pd.DateOffset(months=3)-date).dt.days
    def phase(period,last):
        t = 90*(period-last)/horizon
        return np.nan_to_num(np.exp(-.5*((t.to_numpy()[:,None]-np.array([0,20,45,70,90]))/np.array([9,14,22,14,9]))**2))
    usual = phase(whole.period,whole['last'])
    variants = {}
    for key in ('sku','family'):
        new = clock(shares[shares[key]<.5]).reindex(whole.index)
        ids = whole.index[(whole.n>=4)&(new.n>=2)&(new.n<whole.n)]
        shift = phase(new.period,new['last'])-usual
        change = pd.DataFrame(shift,index=whole.index).add_prefix('phase_')
        rec = (new['last']-whole['last']).fillna(0)
        change['last_linked'] = (rec>0).astype(float)
        change['portion'] = 1-new.n/whole.n
        variants[key] = (ids,change)
    return variants


def run():
    c = load_cohorts()
    frames = features(c)
    def predict(history,ref):
        return {key:supported_prediction(c,history,ref,ids,frame,direction='signed')
                for key,(ids,frame) in frames.items()}
    trial(c,predict,'followup_receipts')


if __name__ == '__main__':
    run()
