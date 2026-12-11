import argparse
from pathlib import Path

import pandas as pd


def main():
    parser = argparse.ArgumentParser(description="Convert a parquet file to CSV in the same folder.")
    parser.add_argument("path", help="Path to the .parquet file")
    args = parser.parse_args()

    parquet_path = Path(args.path)
    csv_path = parquet_path.with_suffix(".csv")

    df = pd.read_parquet(parquet_path)
    df.to_csv(csv_path, index=False, encoding="utf-8-sig")

    print(f"Saved {len(df)} rows to: {csv_path}")


if __name__ == "__main__":
    main()