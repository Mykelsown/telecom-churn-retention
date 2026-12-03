import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import matplotlib

matplotlib.use("Agg")


@pytest.fixture
def joined():
    """A small synthetic customer table with the joined Client + Record schema."""
    from make_synthetic_data import make

    client, record = make(1500, np.random.default_rng(3))
    return client.merge(record, on="Customer_ID")
