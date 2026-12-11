import argparse

import pandas as pd


def main():
    parser = argparse.ArgumentParser(description="Show the columns of a parquet file and one example row.")
    parser.add_argument("path", help="Path to the .parquet file")
    args = parser.parse_args()

    df = pd.read_parquet(args.path)

    print(f"File: {args.path}")
    print(f"Rows: {len(df)}  |  Columns: {len(df.columns)}")

    print("\n=== Columns ===")
    for col in df.columns:
        print(f"- {col} ({df[col].dtype})")

    print("\n=== Example (row 0) ===")
    row = df.iloc[0]
    for col in df.columns:
        print(f"\n[{col}]")
        print(row[col])

    print("\n=== Rows per lang_pair ===")
    if "lang_pair" in df.columns:
        counts = df["lang_pair"].value_counts().sort_index()
        print(f"Combinations: {len(counts)}")
        for lang_pair, n in counts.items():
            print(f"- {lang_pair}: {n}")
    else:
        print("No 'lang_pair' column in this file.")


if __name__ == "__main__":
    main()