"""Combine cadence evidence with predictions of the next department at historical transitions."""
from scipy.special import expit,logit
from research.exp_department_exception import supported_prediction
from research.exp_elastic_histories import trial
from research.exp_phrase_gate import load_cohorts
from research.exp_precision_buffer import baseline,order_band
from research.exp_precision_weighted_cadence import make_predictor as cadence_predictor
from research.exp_predictive_context import features


def make_predictor(c):
    estimate = cadence_predictor(c)
    context,_ = features(c)
    destination = context.iloc[:,:5]
    def predict(history,ref):
        cadence = estimate(history,ref)['pair_variance']
        forecast = supported_prediction(c,history,ref,destination.index,destination,direction='signed')
        # Add evidence for the next department to the adjusted cadence scores,
        # limiting how far it can move a shopper across the top-20% boundary.
        direct = cadence.copy()
        changed = (forecast-ref).abs().gt(1e-12)
        direct.loc[changed] = expit(logit(cadence.loc[changed])+logit(forecast.loc[changed])-logit(ref.loc[changed]))
        protected = order_band(cadence,direct,0,.2)
        halfway = (protected+direct)/2
        return {'protected':protected,'half_crossing':halfway,'direct':direct}
    return predict


def run():
    c = load_cohorts()
    jan,record,_ = baseline(c)
    trial(c,make_predictor(c),'recipient_destination',reference=lambda _: (jan,record))


if __name__ == '__main__':
    run()
