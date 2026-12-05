"""Reorder existing shortlist members using a customer's history of next-department forecasts."""
from research.exp_department_exception import supported_prediction
from research.exp_elastic_histories import trial
from research.exp_phrase_gate import load_cohorts
from research.exp_precision_buffer import baseline,order_band
from research.exp_predictive_context import features


def make_predictor(c):
    contexts,_ = features(c)
    destination = contexts.iloc[:,:5]
    def predict(history,ref):
        direct = supported_prediction(c,history,ref,destination.index,destination,direction='signed')
        return {key:order_band(ref,direct,start,.20) for key,start in [('all_top',0),('uncertain',.07)]}
    return predict


def run():
    c = load_cohorts()
    jan,record,_ = baseline(c)
    trial(c,make_predictor(c),'destination_order',reference=lambda _: (jan,record))


if __name__ == '__main__':
    run()
