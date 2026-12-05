"""Combine independently fitted recipient and median-interval evidence inside the shortlist."""
import numpy as np
from scipy.special import expit,logit
from research.exp_department_exception import supported_prediction
from research.exp_elastic_histories import trial
from research.exp_median_evidence import features as median_features
from research.exp_phrase_gate import load_cohorts
from research.exp_precision_buffer import baseline,order_band
from research.exp_recipient_departments import features as recipient_features


def run():
    c = load_cohorts()
    jan,record,frame = baseline(c)
    clocks,stable = median_features(c)
    recipients = recipient_features(c)['all_recipients']
    ids = clocks.index[stable.loc[clocks.index]]
    def predict(history,ref):
        cadence = supported_prediction(c,history,ref,ids,clocks,direction='signed')
        streams = supported_prediction(c,history,ref,recipients.index,recipients,direction='signed')
        lo = frame.start.loc[ref.index[0]]
        bands = {'uncertain':order_band(ref,cadence,lo,.20),'full_top':order_band(ref,cadence,0,.20)}
        # Add each customer's within-list cadence increment to their stream
        # model. Either increment is zero for shoppers it does not cover.
        results = {}
        for name,band in bands.items():
            active = (streams.ne(ref) & band.ne(ref))
            pred = band.where(band.ne(ref),streams)
            pred.loc[active] = expit(logit(streams.loc[active])+logit(band.loc[active])-logit(ref.loc[active]))
            results[name] = pred
        return results
    trial(c,predict,'recipient_cadence',reference=lambda _: (jan,record))


if __name__ == '__main__':
    run()
