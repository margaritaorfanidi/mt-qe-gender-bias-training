"""Small helpers shared by the data preparation scripts."""
import torch

from config import SOURCE_LANGUAGES, TARGET_LANGUAGES


def get_gpu_count():
    if torch.cuda.is_available():
        print("CUDA GPU available.")
        print("Number of GPUs used:", 1)
        print("GPU 0:", torch.cuda.get_device_name(0)
        )
        return 1
    else:
        print("CUDA GPU not available. Using CPU.")
        return 0


def validate_parquet(file_path):
    with open(file_path, "rb") as file:
        start_bytes = file.read(4)
        file.seek(-4, 2)
        end_bytes = file.read(4)

    return start_bytes == b"PAR1" and end_bytes == b"PAR1"


def show_example(df):
    example = (df.head(1)).iloc[0]  
    for column in example.index:
        print(f"{column}: {example[column]}")



def validate_inputs(source_language,target_language, batch_size):

    if source_language not in SOURCE_LANGUAGES:
        raise ValueError(
            f"Invalid source language: {source_language}. "
            f"Valid options are: {SOURCE_LANGUAGES}"
        )

    if target_language not in TARGET_LANGUAGES:
        raise ValueError(
            f"Invalid target language: {target_language}. "
            f"Valid options are: {TARGET_LANGUAGES}"
        )
    if batch_size <= 0:
        raise ValueError("Batch size must be greater than zero.")
