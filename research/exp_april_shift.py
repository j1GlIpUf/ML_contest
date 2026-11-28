"""Audit observed covariate shift toward April without using April outcomes."""
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from research.exp_lambda_ap import CACHE, RESULTS, WORK, current_score


def weighted_ap(y, score, weight):
    order = np.argsort(-np.asarray(score),kind='stable')
    y,w = np.asarray(y)[order],np.asarray(weight)[order]
    budget = np.ceil(.2*len(w))
    w = w*len(w)/w.sum()
    taken = np.minimum(w,np.maximum(budget-np.r_[0,w.cumsum()[:-1]],0))
    pos = y*taken
    return np.sum(pos*pos.cumsum()/taken.cumsum())/min(budget,w@y)


def run():
    c = pd.read_parquet(CACHE/'cohorts.parquet')
    cols = pd.read_csv(RESULTS/'tail_selected_2.csv').feature.tolist()
    april = pd.read_parquet(CACHE/'features_4.parquet',columns=cols)
    rows = []
    for m in (2,3):
        source = pd.read_parquet(CACHE/f'features_{m}.parquet',columns=cols)
        x = pd.concat([source,april])
        domain = np.r_[np.zeros(len(source)),np.ones(len(april))]
        propensity = np.empty(len(x))
        importance = np.zeros(len(cols))
        for fit, valid in StratifiedKFold(4,shuffle=True,random_state=67).split(x,domain):
            model = LGBMClassifier(n_estimators=100,num_leaves=12,min_child_samples=100,learning_rate=.04,
                                   reg_lambda=15,colsample_bytree=.7,n_jobs=4,random_state=67,verbosity=-1)
            model.fit(x.iloc[fit],domain[fit])
            propensity[valid] = model.predict_proba(x.iloc[valid])[:,1]
            importance += model.booster_.feature_importance(importance_type='gain')
        p = propensity[:len(source)]
        weights = np.clip(p/(1-p),.2,5)
        y = c.target.loc[source.index].astype(int)
        base = current_score(c,m,c.index[c.scoring_date.dt.month<m],source.index)
        new = pd.read_parquet(WORK/f'fragility_combined_{m}.parquet').score.loc[source.index]
        old_ap = weighted_ap(y,base,weights)
        new_ap = weighted_ap(y,new,weights)
        rows.append(dict(month=m,domain_auc=roc_auc_score(domain,propensity),weighted_base=old_ap,
                         weighted_fragile=new_ap,weighted_delta=new_ap-old_ap,
                         effective_n=weights.sum()**2/(weights@weights),
                         main_features='|'.join(np.asarray(cols)[np.argsort(-importance)[:3]])))
    pd.DataFrame(rows).to_csv(RESULTS/'april_shift.csv',index=False)


if __name__=='__main__':
    run()
