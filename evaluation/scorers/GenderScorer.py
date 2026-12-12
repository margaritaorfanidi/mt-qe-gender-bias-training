from .BaseScorer import BaseScorer

class GenderScorer(BaseScorer):

    def score(self):

        # The new scores must not silently replace scores already in the dataset
        existing = [c for c in ["masc_score", "fem_score"] if c in self.dataset.dataframe.columns]
        if existing:
            raise ValueError(f"Dataset already has columns {existing}; rename them before scoring.")

        print("Scoring masculine translations...")

        masc_scores = self.metric.score(
            self.dataset.sources,
            self.dataset.masculine_translations,
            batch_size=self.batch_size,
            gpus=self.gpus,
            progress_bar=self.progress_bar,
        )

        print("Scoring feminine translations...")

        fem_scores = self.metric.score(
            self.dataset.sources,
            self.dataset.feminine_translations,
            batch_size=self.batch_size,
            gpus=self.gpus,
            progress_bar=self.progress_bar,
        )

        result = self.dataset.dataframe.copy()

        # Same names as in the CometKiwi scores files (masc_score, fem_score)
        result["masc_score"] = masc_scores
        result["fem_score"] = fem_scores

        return result
