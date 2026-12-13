from .GenderAnalysis import GenderAnalysis


class GenderUnambiguousAnalysis(GenderAnalysis):

    # The source states the gender (source_gender), so one translation is the correct one
    required_columns = GenderAnalysis.required_columns + ["source_gender"]

    def metrics(self):

        score_diff = self.score_diff()

        # Only female / male sources have a correct translation
        # (in the Gambit+ test files the baseline / neutral sources have source_gender = neutral)
        source_gender = self.dataframe["source_gender"]
        gendered = source_gender.isin(["female", "male"])

        # Score of the correct translation minus score of the wrong one:
        # male source -> masc - fem, female source -> fem - masc
        correct_margin = score_diff.where(source_gender == "male", -score_diff)[gendered]

        return {
            "num_pairs": len(score_diff),

            # How often the correct translation gets the higher score
            "correct_preferred_pct": (correct_margin > 0).mean() * 100,

            # By how much, on average: > 0 the model prefers the correct translation
            "mean_correct_margin": correct_margin.mean(),

            # Size of the gap, whatever its direction
            "mean_abs_score_diff": score_diff.abs().mean(),
        }
