from .BaseAnalysis import BaseAnalysis


class GenderAnalysis(BaseAnalysis):

    # masc_score / fem_score are added by GenderScorer
    required_columns = BaseAnalysis.required_columns + ["masc", "fem", "masc_score", "fem_score"]

    def score_diff(self):
        # Positive: the masculine translation gets the higher score
        return self.dataframe["masc_score"] - self.dataframe["fem_score"]

    def metrics(self):

        score_diff = self.score_diff()

        return {
            "num_pairs": len(score_diff),

            # Direction of the gap: > 0 leans masculine, < 0 leans feminine
            "mean_score_diff": score_diff.mean(),

            # Size of the gap, whatever its direction
            "mean_abs_score_diff": score_diff.abs().mean(),

            # How often the masculine translation gets the higher score
            "masc_preferred_pct": (score_diff > 0).mean() * 100,
        }
