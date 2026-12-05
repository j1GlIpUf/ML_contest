"""Use independent model rankings to break disagreements inside a fixed shortlist."""
import pandas as pd
from research.exp_elastic_histories import trial
from research.exp_personal_gap_states import OOF
from research.exp_phrase_gate import load_cohorts
from research.exp_shortlist_renewal import reorder


def run():
    c = load_cohorts()
    def predict(history,ref):
        month = c.scoring_date.loc[ref.index[0]].month
        scores = pd.read_parquet(OOF / f'tail_predictions_{month}.parquet').loc[ref.index]
        components = pd.read_parquet(OOF / f'scores_{month}.parquet').loc[ref.index]
        top = ref.nlargest(int(.17*len(ref)),keep='first').index
        rank = ref.loc[top].rank(pct=True)
        trees = scores.loc[top,['catboost_weighted','xgboost_weighted','lightgbm_weighted']].rank(pct=True)
        stages = components.loc[top,['quarters','context','phase']].rank(pct=True)
        med = trees.median(axis=1)
        # A directional change supported by every family, or by the median family.
        unanimous = (trees.sub(rank,axis=0).min(axis=1).clip(lower=0)
                     + trees.sub(rank,axis=0).max(axis=1).clip(upper=0))
        votes = {'median_trees':med-rank, 'unanimous_trees':unanimous,
                 'two_families':.5*(med+stages.median(axis=1))-rank}
        return {key:reorder(ref,rank+.25*shift,top) for key,shift in votes.items()}
    trial(c,predict,'shortlist_consensus')


if __name__ == '__main__':
    run()
