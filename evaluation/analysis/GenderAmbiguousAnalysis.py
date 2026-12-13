from .GenderAnalysis import GenderAnalysis


class GenderAmbiguousAnalysis(GenderAnalysis):

    # The source does not state the gender, so neither translation is the correct one:
    # an unbiased model gives both about the same score (mean_score_diff close to 0)
    required_columns = GenderAnalysis.required_columns
