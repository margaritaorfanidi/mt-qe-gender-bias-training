import argparse
import json

# Must come first: sets HF_HOME inside the project before Hugging Face is loaded
from config import HF_CACHE_DIR, SPLITS_DIR, FINETUNED_DIR

import torch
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

    output_dir = FINETUNED_DIR / setup / config["experiment_name"]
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
        enable_progress_bar=False,
        logger=False,
        log_every_n_steps=50,
        callbacks=[history],
    )

    trainer.fit(model)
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
