"""Transfer the confirmed timing specialist to other stable-department histories."""
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold
from research.exp_department_exception import record_scores, receipts_by_category
from research.exp_elastic_histories import trial
from research.exp_personal_gap_states import RESULTS, score
from research.exp_phrase_gate import load_cohorts
from research.exp_pure_department_donor import predictor, data


def confirmation(c):
    jan, previous, original = record_scores(c, include_original=True)
    donor = predictor(c)
    history = jan
    record = {}
    report = pd.read_csv(RESULTS/'department_confirmation.csv').query("variant=='with_donor'").set_index('month')
    for month in (2,3,4):
        ref = previous[month]
        base = logit(ref.clip(.001,.999))
        signal = base-logit(original[month].loc[ref.index].clip(.001,.999))
        active = signal.abs() > 1e-12
        reinforced = ref.copy()
        reinforced[active] = expit((base+(.825/.65-1)*signal)[active])
        estimated = donor(history,reinforced)['combined']
        ids = reinforced.nlargest(round(.15*len(ref)),keep='first').index
        pred = reinforced.copy()
        pred.loc[estimated.loc[ids].sort_values(kind='stable').index] = np.sort(reinforced.loc[ids].to_numpy())
        if month < 4:
            ap, k = score(c.target.loc[pred.index], pred)
            assert abs(ap-report.loc[month,'ap20']) < 1e-12 and k==report.loc[month,'buyers']
        else:
            published = pd.read_csv(RESULTS/'department_confirmation_kaggle.csv').set_index('customer_id').score
            np.testing.assert_allclose(pred.loc[published.index], published, atol=1e-14, rtol=0)
        record[month] = pred
        history = pd.concat([history,ref])
    return jan,record


def specialist(c,x,fit,hold,ref,due):
    def estimate(ids):
        mdl = LogisticRegression(C=2,max_iter=400).fit(x.loc[ids],c.target.loc[ids])
        return mdl.decision_function(x.loc[hold])
    combined = estimate(fit)
    repeats = [estimate(fit[a]) for a,_ in KFold(6,shuffle=True,random_state=241).split(fit)]
    error = np.sqrt(5*np.var(repeats,axis=0))
    initial = logit(ref.loc[hold].clip(.001,.999))
    trust = expit((100-np.abs(due.loc[hold]-45))/12)
    out = ref.copy()
    out.loc[hold] = expit(initial+.35*trust*np.maximum(0,combined-initial-error))
    return out


def run():
    c = load_cohorts()
    pure,mixed,x,due = data(c)
    raw = receipts_by_category(c)
    counts = raw.groupby(['customer_id','age','order_id','category']).size().unstack(fill_value=0)
    mode = counts.idxmax(axis=1)
    g = mode.groupby(level='customer_id')
    fixed = g.nunique().eq(1)
    short = fixed.index[fixed & g.size().between(2,3)]
    def predict(history,ref):
        earlier = history.index.intersection(pure.append(mixed))
        variants = {'pure':specialist(c,x,earlier,ref.index.intersection(pure),ref,due)}
        train = history.index.intersection(short.append(pure).append(mixed))
        hold = ref.index.intersection(short)
        variants['short'] = specialist(c,x,train,hold,ref,due)
        combined = variants['pure'].copy()
        combined.loc[hold] = variants['short'].loc[hold]
        variants['both'] = combined
        return variants
    trial(c,predict,'department_extension',reference=confirmation)


if __name__ == '__main__':
    run()
