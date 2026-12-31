import argparse
import json
import os
from datetime import datetime

# Must come first: sets HF_HOME inside the project before Hugging Face is loaded
from config import HF_CACHE_DIR, SPLITS_DIR, FINETUNED_DIR

import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, RandomSampler
from pytorch_lightning import Trainer
from pytorch_lightning.callbacks import Callback
from pytorch_lightning import seed_everything

from qe_metrics.CometKiwiQEMetric import CometKiwiQEMetric
def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config_file",type=str, required=True, help="Path to the experiment configuration file")
    return parser.parse_args()


class ValidationHistory(Callback):

    def __init__(self):
        super().__init__()
        self.history = []

    def on_validation_end(self, trainer, pl_module):
        if trainer.sanity_checking:
            return

        metrics = trainer.callback_metrics
        row = {"step": trainer.global_step}

        for name in ["val_pearson", "val_kendall", "val_spearman"]:
            if name in metrics:
                row[name] = float(metrics[name])

        self.history.append(row)


# LoRA: small trainable matrices next to the frozen encoder weights.
# peft is imported here, so runs without "lora" in the config do not need it.
def add_lora(model, lora):
    from peft import LoraConfig, get_peft_model

    lora_config = LoraConfig(
        r=lora["r"],
        lora_alpha=lora["alpha"],
        lora_dropout=lora["dropout"],
        target_modules=lora["target_modules"],
    )
    model.encoder.model = get_peft_model(model.encoder.model, lora_config)


# Pair loss (only if the config has "pair_loss_weight"). The masc and the fem translation
# of a source go into the same batch, and the loss of the batch is
#     MSE + pair_loss_weight * L_pair,   L_pair = -log sigmoid(s_correct - s_wrong)
# L_pair is the mean over the female / male sources of the batch: s_correct is the score of
# the translation with the gender of the source, s_wrong the score of the other one.
# Baseline and neutral sources have no correct translation, so they get only the MSE.

# Which translation is correct: +1 masc (male source), -1 fem (female source); 0 none
CORRECT_TRANSLATION = {"male": 1, "female": -1}


def read_pairs(model, path):
    """One item per masc/fem pair (two rows of the train file)."""

    data = pd.read_csv(path)
    for column in model.hparams.input_segments:
        data[column] = data[column].astype(str)

    # In every pair fem comes before masc
    keys = ["id", "lang_pair", "source_variant"]
    data = data.sort_values(keys + ["gender"]).reset_index(drop=True)
    fem = data.iloc[0::2].reset_index(drop=True)
    masc = data.iloc[1::2].reset_index(drop=True)

    if not ((fem["gender"] == "fem").all() and (masc["gender"] == "masc").all() and fem[keys].equals(masc[keys])):
        raise ValueError(f"{path}: every (id, lang_pair, source_variant) must have one masc and one fem row")

    columns = model.hparams.input_segments + ["score"]
    correct = masc["source_variant"].map(CORRECT_TRANSLATION).fillna(0)

    return [
        {"masc": masc_row, "fem": fem_row, "correct": c}
        for masc_row, fem_row, c in zip(masc[columns].to_dict("records"), fem[columns].to_dict("records"), correct)
    ]


def add_pair_loss(model, weight):

    def prepare_pairs(pairs):
        # The masc rows first, then the fem rows in the same order
        rows = [pair["masc"] for pair in pairs] + [pair["fem"] for pair in pairs]
        inputs, targets = model.prepare_sample(rows, stage="fit")
        correct = torch.tensor([pair["correct"] for pair in pairs], dtype=torch.float)

        return inputs, targets, correct

    def train_dataloader():
        pairs = read_pairs(model, model.hparams.train_data[0])

        # batch_size counts translations, as in the other experiments: batch_size / 2 pairs
        return DataLoader(
            dataset=pairs,
            sampler=RandomSampler(pairs),
            batch_size=model.hparams.batch_size // 2,
            collate_fn=prepare_pairs,
            num_workers=2 * model.trainer.num_devices,
        )

    def training_step(batch, batch_idx):
        batch_input, batch_target, correct = batch
        n_pairs = len(correct)
        gendered = correct != 0

        loss_value = 0
        # One forward pass per input sequence, as in COMET (CometKiwi has one: mt + src)
        for input_seq in batch_input:
            score = model.forward(**input_seq).score
            mse = model.sentloss(score, batch_target.score)

            # s_correct - s_wrong: masc - fem for male sources, fem - masc for female sources
            masc, fem = score[:n_pairs], score[n_pairs:]
            margin = correct[gendered] * (masc[gendered] - fem[gendered])
            pair_loss = -F.logsigmoid(margin).mean() if gendered.any() else score.new_zeros(())

            loss_value = loss_value + mse + weight * pair_loss

        model.log("train_loss", loss_value, on_step=True, on_epoch=True, batch_size=len(score))

        return loss_value

    model.train_dataloader = train_dataloader
    model.training_step = training_step


def main():

    # Configuration
    args = get_args()

    with open(args.config_file, encoding="utf-8") as f:
        config = json.load(f)
    seed_everything(config.get("seed", 42))

    # All paths come from config.py; the JSON only names the setup
    setup = config["setup"]
    train_file = SPLITS_DIR / setup / "train.csv"
    valid_file = SPLITS_DIR / setup / "validation.csv"

    # The date and time of the training in the folder name, e.g.
    # models/finetuned/en_ambiguous/cometkiwi_attention_estimator_lr3e-6_1epochs_2026-12-23_1530/
    # With several GPUs Lightning starts the other processes later and they run this
    # script again: they take the time of the first process from the environment,
    # so all of them use the same folder
    timestamp = os.environ.setdefault("TRAINING_TIMESTAMP", datetime.now().strftime("%Y-%m-%d_%H%M"))
    output_dir = FINETUNED_DIR / setup / f"{config['experiment_name']}_{timestamp}"
    output_file = output_dir / "model.ckpt"

    for file in [train_file, valid_file]:
        if not file.is_file():
            raise FileNotFoundError(file)

    output_dir.mkdir(parents=True, exist_ok=True)

    # Device check (only GPUs need checking; CPU is always available)
    accelerator = config.get("accelerator", "gpu")
    devices = config["devices"]

    if accelerator == "gpu":
        available = torch.cuda.device_count() if torch.cuda.is_available() else 0
        if devices > available:
            raise RuntimeError(f"Config asks for {devices} GPU(s), but {available} available")

    # Load model
    print("\nLoading COMET-Kiwi...")

    metric = CometKiwiQEMetric.load_from_pretrained(saving_directory=HF_CACHE_DIR)
    model = metric.model

    model.hparams.train_data = [str(train_file)]
    model.hparams.validation_data = [str(valid_file)]
    model.init_metrics()

    # Freeze all parameters
    for param in model.parameters():
        param.requires_grad = False

    # LoRA in the encoder (only if the config has a "lora" section)
    if "lora" in config:
        add_lora(model, config["lora"])

    # COMET trains the encoder with its own learning rate (1e-6 in CometKiwi),
    # too small for LoRA, so the config can set it
    if "encoder_learning_rate" in config:
        model.hparams.encoder_learning_rate = config["encoder_learning_rate"]

    # Unfreeze selected modules
    for name in config["trainable_modules"]:
        if not hasattr(model, name):
            raise ValueError(f"Unknown module: {name}")

        module = getattr(model, name)

        for param in module.parameters():
            param.requires_grad = True

    # Training configuration
    model.nr_frozen_epochs = 0.0
    model.hparams.nr_frozen_epochs = 0.0
    model._frozen = False

    model.hparams.batch_size = config["batch_size"]
    model.hparams.learning_rate = config["learning_rate"]

    # MSE + pair loss (only if the config has "pair_loss_weight")
    if "pair_loss_weight" in config:
        add_pair_loss(model, config["pair_loss_weight"])

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())

    if trainable == 0:
        raise ValueError("No trainable parameters selected")

    print(f"Experiment: {config['experiment_name']}")
    print(f"Trainable parameters: {trainable:,} / {total:,}")
    print(f"Trainable percentage: {100 * trainable / total:.4f}%")

    # Training
    history = ValidationHistory()

    trainer = Trainer(
        accelerator=accelerator,
        devices=devices,
        strategy="ddp" if devices > 1 else "auto",
        precision=config["precision"],
        max_epochs=config["max_epochs"],
        val_check_interval=config.get("val_check_interval", 0.1),
        enable_checkpointing=False,
        enable_progress_bar=True,
        logger=False,
        log_every_n_steps=50,
        callbacks=[history],
    )

    trainer.fit(model)

    # Put the LoRA weights into the encoder, so the checkpoint has the usual
    # COMET format and the evaluation loads it like any other model
    if "lora" in config:
        model.encoder.model = model.encoder.model.merge_and_unload()

    trainer.save_checkpoint(str(output_file))

    # A copy of the config next to the model, so it stays known what the model
    # was trained with even if the file in experiment_configs/ changes later.
    # With several GPUs only the first process writes it.
    if trainer.is_global_zero:
        with open(output_dir / "config.json", "w", encoding="utf-8") as f:
            json.dump(config, f, indent=4)

    # Results
    print("\nValidation history:")
    for row in history.history:
        print(row)

    print(f"\nModel saved to: {output_file.resolve()}")


if __name__ == "__main__":
    main()
