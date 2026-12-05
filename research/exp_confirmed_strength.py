"""Use independent timing and residual agreement to strengthen the stable-department prediction."""
import numpy as np
from scipy.special import expit,logit
from research.exp_department_shrinkage import make_predictor
from research.exp_elastic_histories import trial
from research.exp_precision_buffer import baseline,order_band
from research.exp_phrase_gate import load_cohorts
from research.exp_pure_department_donor import data,predictor


def run():
    c = load_cohorts()
    jan,record,frame = baseline(c)
    slope = make_predictor(c)
    timing = predictor(c)
    _,mixed,_,_ = data(c)
    def predict(history,ref):
        full = slope(history,ref)['full']
        original = frame.strength.loc[ref.index]
        confirmation = timing(history,original)['agreement']
        group = ref.index.intersection(mixed)
        odds = lambda p: logit(p.clip(.001,.999))
        shift = (odds(full.loc[group])-odds(original.loc[group])).clip(lower=0)
        independent = (odds(confirmation.loc[group])-odds(original.loc[group])).clip(lower=0)
        def apply(change):
            pred = ref.copy()
            active = change.index[change.gt(1e-10)]
            pred.loc[active] = expit(odds(ref.loc[active])+change.loc[active])
            return pred
        proven = apply(np.minimum(shift,independent))
        stronger = apply(shift)
        start = frame.start.loc[ref.index[0]]
        return {'agreement':proven, 'within_top':order_band(ref,stronger,0,.2),
                'within_band':order_band(ref,stronger,start,.2)}
    trial(c,predict,'confirmed_strength',reference=lambda _: (jan,record))


if __name__ == '__main__':
    run()
