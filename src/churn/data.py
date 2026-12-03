"""Load and join the two client files."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from .config import ID_COL, TARGET


def load(data_dir: Path, expected_rows: int | None = 100_000) -> pd.DataFrame:
    """Join Client.csv and Record.csv on Customer_ID and check the result.

    ``expected_rows`` guards against a partial or duplicated join; pass ``None`` to skip
    the row-count check (e.g. for synthetic data of another size).
    """
    client_path, record_path = data_dir / "Client.csv", data_dir / "Record.csv"
    for p in (client_path, record_path):
        if not p.exists():
            raise FileNotFoundError(f"{p} not found. See data/README.md or run scripts/make_synthetic_data.py.")

    client = pd.read_csv(client_path)
    record = pd.read_csv(record_path)
    df = client.merge(record, on=ID_COL, how="inner")

    if expected_rows is not None and len(df) != expected_rows:
        raise ValueError(f"expected {expected_rows} customers after the join, got {len(df)}")
    if not df[ID_COL].is_unique:
        raise ValueError(f"duplicate {ID_COL} values after the join")
    if TARGET not in df.columns:
        raise ValueError(f"no {TARGET} column in Record.csv")
    return df
