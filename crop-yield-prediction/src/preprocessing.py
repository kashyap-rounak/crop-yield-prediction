"""Prepare global observations and fit fold-local feature transformations."""

import hashlib
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Memory
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src import config as c


def annual_yields(frame: pd.DataFrame) -> pd.DataFrame:
    """Average repeated country-crop observations within a calendar year.

    Args:
        frame: Observations containing the grouping keys and yield.
    Returns:
        One observed yield per country, crop and year.
    """
    return frame.groupby(c.KEY, as_index=False, observed=True)[c.TARGET].mean()


def iqr_bounds(frame: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """Calculate column-wise Tukey fences for observed numeric values.

    Args:
        frame: Numeric reference observations.
    Returns:
        Lower and upper fences indexed by column.
    """
    low, high = frame.quantile(0.25), frame.quantile(0.75)
    spread = 1.5 * (high - low)
    return low - spread, high + spread


def prepare(raw: pd.DataFrame) -> pd.DataFrame:
    """Clean observations and join only the exact previous calendar year's yield.

    Args:
        raw: Source records from all countries.
    Returns:
        Chronological observations with interaction, lag and descriptive audit flags.
    Raises:
        ValueError: If required fields or usable observations are missing.
    """
    required = c.KEY + c.WEATHER + [c.TARGET]
    missing = set(required).difference(raw.columns)
    if missing:
        raise ValueError(f"Missing CSV columns: {', '.join(sorted(missing))}")
    frame = raw.loc[:, required].copy()
    for col in ["Area", "Item"]:
        frame[col] = frame[col].astype("string").str.strip().replace("", pd.NA)
    for col in ["Year", *c.WEATHER, c.TARGET]:
        frame[col] = pd.to_numeric(frame[col], errors="coerce").replace(
            [np.inf, -np.inf], np.nan
        )
    frame = frame.dropna(subset=c.KEY + [c.TARGET])
    frame = frame.loc[frame.Year.mod(1).eq(0) & frame[c.TARGET].ge(0)].copy()
    if frame.empty:
        raise ValueError(
            "CSV contains no usable country, crop, year and yield records."
        )
    frame["Year"] = frame.Year.astype(int)
    for col in [c.RAIN, c.PEST]:
        frame[col] = frame[col].mask(frame[col] < 0)
    frame[c.INTERACTION] = frame[c.RAIN] * frame[c.TEMP]
    previous = annual_yields(frame).rename(columns={c.TARGET: c.LAG})
    previous["Year"] += 1
    frame = frame.merge(previous, on=c.KEY, how="left", validate="many_to_one")
    audit = frame[c.WEATHER + [c.TARGET]]
    low, high = iqr_bounds(audit)
    flags = (audit.lt(low) | audit.gt(high)).add_suffix("_iqr_flag")
    return (
        frame.join(flags).sort_values(c.KEY[::-1], kind="stable").reset_index(drop=True)
    )


def _read(path: Path, digest: str, version: str) -> pd.DataFrame:
    return prepare(pd.read_csv(path))


def load_data(path: Path = c.RAW) -> pd.DataFrame:
    """Load cached global features and export the processed CSV.

    Args:
        path: Raw Kaggle CSV.
    Returns:
        Prepared global records.
    """
    if not path.is_file():
        raise FileNotFoundError(f"Place yield_df.csv at {path} before training.")
    memory = Memory(c.CACHE, verbose=0)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    version = hashlib.sha256(
        Path(__file__).read_bytes() + Path(c.__file__).read_bytes()
    ).hexdigest()
    frame = memory.cache(_read)(path, digest, version)
    frame.to_csv(c.CLEAN, index=False)
    return frame


class CountryAndFlags(TransformerMixin, BaseEstimator):
    """Pool rare countries and flag extreme predictors using training rows only."""

    def fit(self, X: pd.DataFrame, y: object = None) -> "CountryAndFlags":
        """Learn country frequencies and predictor fences from the training fold."""
        counts = X.Area.value_counts()
        self.countries_ = set(counts[counts >= c.MIN_AREA_ROWS].index) | {
            c.FOCUS_COUNTRY
        }
        self.lower_, self.upper_ = iqr_bounds(X[c.WEATHER])
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Apply learned pooling and append fold-local predictor flags."""
        frame = X.copy()
        frame["Area"] = frame.Area.where(frame.Area.isin(self.countries_), "Other")
        values = frame[c.WEATHER]
        flags = (values.lt(self.lower_) | values.gt(self.upper_)).astype(int)
        return frame.join(flags.add_suffix("_flag"))


def encoder() -> Pipeline:
    """Build an unfitted pipeline for categorical and numeric predictors.

    Returns:
        Fold-local pooling, one-hot encoding, median imputation and scaling.
    """
    numeric = [
        "Year",
        *c.WEATHER,
        c.LAG,
        c.INTERACTION,
        *(x + "_flag" for x in c.WEATHER),
    ]
    numbers = Pipeline(
        [
            (
                "fill",
                SimpleImputer(
                    strategy="median", add_indicator=True, keep_empty_features=True
                ),
            ),
            ("scale", StandardScaler()),
        ]
    )
    columns = ColumnTransformer(
        [
            (
                "category",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                ["Area", "Item"],
            ),
            ("numeric", numbers, numeric),
        ],
        verbose_feature_names_out=False,
    )
    return Pipeline([("pool", CountryAndFlags()), ("columns", columns)])


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    logging.info("Prepared %d global observations", len(load_data()))
