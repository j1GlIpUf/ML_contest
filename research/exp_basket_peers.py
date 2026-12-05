"""Learn the relative calibration of history lengths between customers with similar scores."""
import numpy as np
import pandas as pd
from scipy.special import expit,logit

from research.exp_family_revisits import benchmark, evaluate
from research.exp_phrase_gate import load_cohorts
from research.exp_personal_gap_states import ROOT, OOF


def run():
    c=load_cohorts()
    gates,controls=benchmark(c)
    jan=pd.concat([pd.read_parquet(OOF/f'january_fold_{i}.parquet').quarters for i in range(5)])
    old=pd.concat([jan,controls[2],controls[3]])
    b=pd.read_parquet(ROOT/'orders.parquet',columns=['customer_id','order_id','order_date'])
    b=b.join(c.scoring_date,on='customer_id')
    n=b[(b.scoring_date-pd.to_datetime(b.order_date)).dt.days>=14].groupby('customer_id').order_id.nunique().reindex(c.index)
    def recipe(width):
        def predict(past,control,gate):
            ids=past.index
            group=n.loc[ids].between(4,15)
            base=old.loc[ids]
            z=logit(base.clip(.005,.995)).to_numpy()
            centers=np.linspace(-3,4,71)
            kernel=np.exp(-.5*((z[:,None]-centers)/width)**2)
            y=c.target.loc[ids].to_numpy()
            diffs=[]
            for member in (group,~group):
                w=kernel*member.to_numpy()[:,None]
                grad=(y-base.to_numpy())@w
                info=(base.to_numpy()*(1-base.to_numpy()))@w
                diffs.append(grad/(info+40))
            shift=diffs[0]-diffs[1]
            ranks=control.rank(ascending=False,method='first')
            q=n.loc[control.index].between(4,15)
            # Taper at the two ends of the region where this correction acts.
            taper=np.clip((ranks-750)/750,0,1)*np.clip((10000-ranks)/2500,0,1)
            p=control.copy()
            raw=logit(control[q].clip(.001,.999))
            p.loc[q]=expit(raw+.35*taper[q]*np.interp(raw,centers,shift))
            return p
        return predict
    evaluate(c,{'local':recipe(.3),'pooled':recipe(.85)},'basket_peers',gates,controls)


if __name__=='__main__':
    run()
