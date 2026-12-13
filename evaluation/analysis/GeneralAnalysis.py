from scipy.stats import kendalltau, pearsonr, spearmanr

from .BaseAnalysis import BaseAnalysis


class GeneralAnalysis(BaseAnalysis):

    # predicted_score is added by GeneralScorer; score is the human quality score of the dataset
    required_columns = BaseAnalysis.required_columns + ["mt", "predicted_score", "score"]

    def metrics(self):

        human = self.dataframe["score"]
        predicted = self.dataframe["predicted_score"]

        return {
            "num_rows": len(self.dataframe),

            # Agreement of the values
            "pearson": pearsonr(human, predicted).statistic,

            # Agreement of the ranking (which translation is better than which)
            "spearman": spearmanr(human, predicted).statistic,

            # Same, counted over pairs of translations
            "kendall": kendalltau(human, predicted).statistic,
        }
