"""Build and persist categorical encoders from the training dataset.

Usage:
    python build_encoders.py --data fraudTrain.csv --out encoders.pkl

This script should be run during training to ensure the exact same encoders
are reused in production (e.g., Streamlit app). Unseen categories at inference
will map to a dedicated unknown token to avoid crashes and feature drift.
"""

from __future__ import annotations

import argparse
import pathlib

import pandas as pd

from encoding_utils import UNKNOWN_TOKEN, fit_encoders, save_encoders

CAT_COLS = ["category", "gender", "city", "state", "job"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fit and persist categorical encoders.")
    parser.add_argument("--data", default="fraudTrain.csv", help="Path to the training CSV.")
    parser.add_argument("--out", default="encoders.pkl", help="Where to save the encoders artifact.")
    parser.add_argument("--unknown-token", default=UNKNOWN_TOKEN, help="Token to use for unseen categories.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_path = pathlib.Path(args.data)
    if not data_path.exists():
        raise FileNotFoundError(f"Training data not found at {data_path.resolve()}")

    df = pd.read_csv(data_path, usecols=CAT_COLS)
    encoders = fit_encoders(df, CAT_COLS, unknown_token=args.unknown_token)

    save_path = pathlib.Path(args.out)
    save_encoders(encoders, str(save_path))

    print(f"Saved encoders to {save_path.resolve()}")
    print(f"Columns encoded: {', '.join(CAT_COLS)}")
    print(f"Unknown token: {args.unknown_token}")


if __name__ == "__main__":
    main()
