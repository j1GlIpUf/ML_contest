"""Average category-transition models by how well they predicted earlier personal orders."""
from collections import defaultdict
import numpy as np
import pandas as pd
from scipy.special import softmax
from research.exp_department_exception import supported_prediction
from research.exp_elastic_histories import trial
from research.exp_precision_buffer import baseline
from research.exp_personal_gap_states import ROOT
from research.exp_phrase_gate import load_cohorts
from research.exp_unseen_transitions import states


def describe(ages, cats, horizon, count):
    cats = tuple(map(int,cats))
    tables = [defaultdict(lambda: np.zeros(count)) for _ in range(4)]
    evidence = np.zeros(4)
    for i, current in enumerate(cats):
        prior = np.full(count,1/count)
        for depth in range(min(i,3)+1):
            suffix = cats[i-depth:i]
            observed = tables[depth][suffix]
            prior = (observed+2*prior)/(observed.sum()+2)
            if i>=3:
                evidence[depth] += np.log(prior[current])
            observed[current] += 1
    predictions = []
    prior = np.full(count,1/count)
    for depth in range(4):
        observed = tables[depth][cats[len(cats)-depth:]]
        prior = (observed+2*prior)/(observed.sum()+2)
        predictions.append(prior)
    # Downweight order-model selection evidence from one short trajectory.
    prob = softmax(.5*evidence-np.arange(4)*.35) @ np.asarray(predictions)
    typical = -np.median(np.diff(ages))
    cat = np.array(cats)
    fallback = np.full(count,typical-ages[-1])
    last_visit = fallback.copy()
    last_pair = fallback.copy()
    step = fallback.copy()
    for dest in np.unique(cat):
        last_visit[dest] = typical-ages[cat==dest][-1]
        transitions = (cat[:-1]==cat[-1]) & (cat[1:]==dest)
        if transitions.any():
            last_pair[dest] = typical-ages[1:][transitions][-1]
            step[dest] = np.median((ages[:-1]-ages[1:])[transitions])-ages[-1]
    def phase(days):
        return np.exp(-.5*((90*days[:,None]/horizon-np.array([0,24,45,66,90]))/[9,15,22,15,9])**2)
    result = []
    for dates in [last_visit,last_pair,step]:
        v = phase(dates)
        result.extend(prob@v-predictions[0]@v)
    return result


def features(c):
    b = states(c)
    catalog = pd.read_parquet(ROOT / 'products.parquet', columns=['category'])
    departments = sorted(catalog.category.dropna().unique())
    b['code'] = pd.Categorical(b.department,categories=departments).codes
    assert b.code.ge(0).all()
    b = b.sort_values(['customer_id','age','order_id'],ascending=[True,False,True])
    n = b.groupby('customer_id').size()
    k = b.groupby('customer_id').code.nunique()
    ids = n.index[(n>=5)&(k>=2)]
    b = b[b.customer_id.isin(ids)]
    key,starts = np.unique(b.customer_id,return_index=True)
    age,cat = b.age.to_numpy(),b.code.to_numpy()
    h = (c.scoring_date+pd.DateOffset(months=3)-c.scoring_date).dt.days.loc[key]
    count = len(departments)
    rows = [describe(age[i:j],cat[i:j],length,count) for i,j,length in zip(starts,np.r_[starts[1:],len(b)],h)]
    return pd.DataFrame(rows,index=key), k


def run():
    c = load_cohorts()
    jan,record,_ = baseline(c)
    x,k = features(c)
    def predict(history,ref):
        blocks = {'destination':(x.index,x.iloc[:,:5]),'transition':(x.index,x),
                  'two_departments':(x.index[k.loc[x.index].eq(2)],x)}
        return {key:supported_prediction(c,history,ref,ids,block,direction='signed') for key,(ids,block) in blocks.items()}
    trial(c,predict,'predictive_context',reference=lambda _: (jan,record))


if __name__ == '__main__':
    run()
