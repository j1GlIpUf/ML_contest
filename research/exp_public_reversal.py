"""Compare fragile_history and the public champion on paired public-sized samples."""
import pandas as pd
from research.exp_lambda_ap import CACHE, RESULTS, WORK, current_score
from research.paired_validation import public_sized_comparison


def run():
    cohort = pd.read_parquet(CACHE/'cohorts.parquet')
    rows = []
    for month in (2, 3):
        fit = cohort.index[cohort.scoring_date.dt.month < month]
        ids = cohort.index[cohort.scoring_date.dt.month == month]
        previous = current_score(cohort, month, fit, ids)
        candidate = pd.read_parquet(WORK/f'fragility_combined_{month}.parquet').score.loc[ids]
        stats = public_sized_comparison(cohort.target.loc[ids], previous, candidate, repetitions=2000)
        rows.append(dict(month=month, **stats))
    pd.DataFrame(rows).to_csv(RESULTS/'public_reversal.csv', index=False)


if __name__ == '__main__':
    run()
