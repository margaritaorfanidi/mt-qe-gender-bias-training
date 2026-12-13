# For each evaluation category there is an analysis class,
# like the dataset and scorer classes.
# It reads a scored file (written by score_dataset.py) and computes the main metrics.

import pandas as pd


class BaseAnalysis:

    # Columns required in the scored file
    required_columns = ["source", "lang_pair"]

    def __init__(self, dataframe):
        self.dataframe = dataframe
        self.validate()

    def validate(self):
        missing = [
            column
            for column in self.required_columns
            if column not in self.dataframe.columns
        ]

        if missing:
            raise ValueError(f"Missing required columns: {missing}")

    def metrics(self):
        """The main metrics of the file, as a dict."""
        raise NotImplementedError

    @classmethod
    def from_parquet(cls, file_path):
        return cls(pd.read_parquet(file_path))
