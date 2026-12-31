"""MetricX-24 (Google) as a QE metric, with the same interface as CometKiwiQEMetric.

It runs in its own environment (metricx/requirements.txt), with the metricx repo
(https://github.com/google-research/metricx, cloned into external/metricx) on
PYTHONPATH, for the model class metricx24.models.MT5ForRegression.

MetricX gives an error score from 0 to 25, where LOWER is better. score() returns
25 - prediction, so that here, as with CometKiwi, HIGHER is better and the
evaluation analysis (e.g. which of masc/fem is preferred) works unchanged.
"""

import torch
from tqdm import tqdm

from .BaseQEMetric import BaseQEMetric


MAX_SCORE = 25


class MetricXQEMetric(BaseQEMetric):

    DEFAULT_MODEL = "google/metricx-24-hybrid-large-v2p6"

    # All MetricX-24 models use the mT5-XL tokenizer
    TOKENIZER = "google/mt5-xl"

    # The models were trained with inputs of at most 1536 tokens
    MAX_INPUT_LENGTH = 1536

    def __init__(self, model, tokenizer):
        super().__init__(model)
        self.tokenizer = tokenizer

    @classmethod
    def _load(cls, model_path, saving_directory=None):
        # Imported here, so the COMET environment does not need the metricx repo
        from transformers import AutoTokenizer
        from metricx24.models import MT5ForRegression

        tokenizer = AutoTokenizer.from_pretrained(cls.TOKENIZER, cache_dir=saving_directory)

        # torch_dtype="auto" as in metricx24/predict.py: the dtype of the checkpoint
        model = MT5ForRegression.from_pretrained(model_path, torch_dtype="auto", cache_dir=saving_directory)
        model.eval()

        return cls(model, tokenizer)

    @classmethod
    def load_from_pretrained(cls, model_name=None, saving_directory=None):
        if model_name is None:
            model_name = cls.DEFAULT_MODEL

        # Downloads only the first time; later it finds the files in saving_directory
        if saving_directory is not None:
            saving_directory = str(saving_directory)

        return cls._load(model_name, saving_directory)

    @classmethod
    def load_from_checkpoint(cls, model_path):
        # A fine-tuned model saved with save_pretrained (a folder)
        return cls._load(str(model_path))

    def _tokenize(self, sources, translations):
        # Same input as metricx24/predict.py in QE mode (no reference),
        # with the final EOS token removed as it does
        texts = [f"source: {src} candidate: {mt}" for src, mt in zip(sources, translations)]

        encoded = self.tokenizer(texts, max_length=self.MAX_INPUT_LENGTH, truncation=True, padding=False)

        return [ids[:-1] for ids in encoded["input_ids"]]

    def score(self, sources, translations, batch_size=32, gpus=1, progress_bar=True):

        device = torch.device("cuda" if gpus > 0 and torch.cuda.is_available() else "cpu")
        self.model.to(device)

        input_ids = self._tokenize(list(sources), list(translations))

        scores = []

        for start in tqdm(range(0, len(input_ids), batch_size), disable=not progress_bar):

            # metricx24/predict.py runs one input at a time; here a batch is padded
            # to its longest input, and the attention mask hides the padding
            batch = self.tokenizer.pad({"input_ids": input_ids[start:start + batch_size]}, return_tensors="pt")

            with torch.no_grad():
                output = self.model(
                    input_ids=batch["input_ids"].to(device),
                    attention_mask=batch["attention_mask"].to(device),
                    # One decoder step, so no cache; with it the metricx code fails in transformers 4.57
                    use_cache=False,
                )

            # Higher is better, as with CometKiwi
            scores.extend((MAX_SCORE - output.predictions.float()).tolist())

        return scores
