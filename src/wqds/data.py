from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd

RISK_MAP = {"Excellent": "Low", "Good": "Moderate", "Fair": "High", "Marginal": "High", "Poor": "High"}
CLASS_ORDER = ["Low", "Moderate", "High"]


def season_from_month(month: pd.Series) -> pd.Series:
    return pd.Series(np.select([
        month.isin([12, 1, 2]), month.isin([3, 4, 5]), month.isin([6, 7, 8])
    ], ["Winter", "Spring", "Summer"], default="Autumn"), index=month.index)


def prepare_dataset(cfg: dict) -> tuple[pd.DataFrame, dict]:
    raw_path = Path(cfg["data"]["raw_file"])
    if not raw_path.exists():
        raise FileNotFoundError(f"Raw dataset not found: {raw_path}")
    raw = pd.read_csv(raw_path, low_memory=False)
    n_raw = len(raw)
    raw["ParsedDate"] = pd.to_datetime(raw[cfg["data"]["date_column"]], errors="coerce", dayfirst=True, format="mixed")
    raw["Year"] = raw["ParsedDate"].dt.year
    raw["Month"] = raw["ParsedDate"].dt.month
    raw["Season"] = season_from_month(raw["Month"])
    n_duplicate = int(raw.duplicated().sum())
    df = raw.drop_duplicates().copy()
    df = df[df["Year"].between(2010, 2023)].copy()
    mask = np.ones(len(df), dtype=bool)
    flagged = {}
    for col, bounds in cfg["physical_ranges"].items():
        lo, hi = bounds
        bad = ~df[col].between(lo, hi)
        flagged[col] = int(bad.sum())
        mask &= ~bad.to_numpy()
    df = df.loc[mask].copy()
    target = cfg["data"]["target_column"]
    df[target] = df[cfg["data"]["category_column"]].map(RISK_MAP)
    df["ActionRisk"] = (df[target] != "Low").astype(int)
    processed = Path(cfg["data"]["processed_file"])
    processed.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(processed, index=False)
    audit = {
        "raw_rows": n_raw, "exact_duplicates": n_duplicate, "final_rows": len(df),
        "date_min": df["ParsedDate"].min(), "date_max": df["ParsedDate"].max(),
        "monitoring_areas": int(df[cfg["data"]["area_column"]].nunique()),
        "missing_total": int(df.isna().sum().sum()), "physical_flags": flagged,
        "class_distribution": df[target].value_counts().to_dict()
    }
    return df, audit


def load_processed(cfg: dict) -> pd.DataFrame:
    path = Path(cfg["data"]["processed_file"])
    if not path.exists():
        return prepare_dataset(cfg)[0]
    return pd.read_csv(path, low_memory=False, parse_dates=["ParsedDate"])


def temporal_split(df: pd.DataFrame, cfg: dict):
    p = cfg["periods"]
    dev = df[df.Year.between(*p["development"])].copy()
    val = df[df.Year.between(*p["validation"])].copy()
    test = df[df.Year.between(*p["test"])].copy()
    return dev, val, test


def stratified_cap(df: pd.DataFrame, target: str, n: int, seed: int) -> pd.DataFrame:
    if len(df) <= n:
        return df.copy()
    blocks = []
    for _, g in df.groupby(target):
        take = max(100, min(len(g), int(n * len(g) / len(df))))
        blocks.append(g.sample(take, random_state=seed))
    return pd.concat(blocks).sample(frac=1, random_state=seed)
