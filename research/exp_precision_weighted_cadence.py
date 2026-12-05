"""Scale changes within the top group by its historical local rate of missed purchases."""
import numpy as np
from scipy.special import expit,logit
from sklearn.isotonic import IsotonicRegression
from research.exp_department_exception import supported_prediction
from research.exp_elastic_histories import trial
from research.exp_median_evidence import features as median_features
from research.exp_phrase_gate import load_cohorts
from research.exp_precision_buffer import baseline,order_band
from research.exp_recipient_departments import features as recipient_features


def error_rate(c,history,ref):
    # All fit probabilities are out of sample and converted to within-month ranks.
    rank = history.groupby(c.scoring_date.loc[history.index]).rank(pct=True,ascending=False,method='first')
    bins = np.minimum((rank*100).astype(int),99)
    miss = (1-c.target.loc[rank.index]).groupby(bins).mean()
    mass = bins.value_counts().loc[miss.index]
    model = IsotonicRegression(increasing=True,out_of_bounds='clip').fit(
        (miss.index.to_numpy()+.5)/100,miss.to_numpy(),sample_weight=mass)
    q = ref.rank(pct=True,ascending=False,method='first')
    return model.predict(q),float(model.predict([.20])[0])


def make_predictor(c):
    clocks,stable = median_features(c)
    recipients = recipient_features(c)['all_recipients']
    ids = clocks.index[stable.loc[clocks.index]]
    def predict(history,ref):
        cadence = supported_prediction(c,history,ref,ids,clocks,direction='signed')
        streams = supported_prediction(c,history,ref,recipients.index,recipients,direction='signed')
        miss,at_boundary = error_rate(c,history,ref)
        scale = np.minimum(1,miss/max(at_boundary,1e-4))
        deltas = logit(cadence.clip(.001,.999))-logit(ref.clip(.001,.999))
        variants = {}
        for name,factor in [('error_rate',scale),('pair_variance',scale*(1-miss)/(1-at_boundary))]:
            candidate = ref.copy()
            active = deltas.abs()>1e-12
            candidate.loc[active] = expit(logit(ref.loc[active].clip(.001,.999))+(deltas*factor).loc[active])
            within = order_band(ref,candidate,0,.2)
            result = streams.copy()
            moved = within.ne(ref)
            result.loc[moved] = expit(logit(streams.loc[moved])+logit(within.loc[moved])-logit(ref.loc[moved]))
            variants[name] = result
        return variants
    return predict


def run():
    c = load_cohorts()
    jan,record,_ = baseline(c)
    trial(c,make_predictor(c),'precision_weighted_cadence',reference=lambda _: (jan,record))


if __name__ == '__main__':
    run()
