"""Regression tests for global cleaning, encoding and time alignment."""

import numpy as np
import pandas as pd
import pytest

from src import config as c
from src.preprocessing import CountryAndFlags, encoder, prepare
from src.train import year_folds


@pytest.fixture
def raw() -> pd.DataFrame:
    """Load the small multicountry CSV for each test."""
    return pd.read_csv(c.FIXTURE)


def test_clean_and_flag(raw: pd.DataFrame) -> None:
    """Keep extreme observations and discard only records without usable labels or keys."""
    frame = prepare(raw)
    assert len(frame) == 11
    assert "Unnamed: 0" not in frame
    assert set(frame.Area) == {"Brazil", "Peru", "India"}
    extreme = frame.loc[frame[c.TARGET].eq(99999)].iloc[0]
    assert all(extreme[k + "_iqr_flag"] for k in c.WEATHER + [c.TARGET])
    assert frame[c.PEST].isna().sum() == 1
    assert extreme[c.INTERACTION] == extreme[c.RAIN] * extreme[c.TEMP]


def test_exact_lag(raw: pd.DataFrame) -> None:
    """Average repeated years and keep lag missing after a calendar gap."""
    frame = prepare(raw).set_index(c.KEY).sort_index()
    assert frame.loc[("India", "Rice", 2001), c.LAG].item() == 110
    assert frame.loc[("Brazil", "Rice", 2001), c.LAG].item() == 180
    assert frame.loc[("India", "Wheat", 2001), c.LAG].item() == 90
    assert np.isnan(frame.loc[("India", "Rice", 2003), c.LAG].item())
    assert frame.loc[("India", "Rice", 2000), c.LAG].isna().all()


def test_fold_local_encoder(raw: pd.DataFrame) -> None:
    """Protect India from rare pooling and encode missing and unseen values safely."""
    frame = prepare(raw)[c.FEATURES]
    train = frame.loc[frame.Year.eq(2000)]
    pool = CountryAndFlags().fit(train)
    assert set(pool.transform(frame).Area) == {"India", "Other"}
    assert (
        pool.transform(frame).loc[frame[c.RAIN].eq(99999), c.RAIN + "_flag"].item() == 1
    )
    pipe = encoder().fit(train)
    encoded = pipe.transform(frame.assign(Item="Unseen"))
    assert np.isfinite(encoded).all()
    names = pipe["columns"].get_feature_names_out()
    assert {"Area_India", "Area_Other", "Item_Rice"} <= set(names)
    assert not any(c.TARGET in name for name in names)


def test_schema_validation(raw: pd.DataFrame) -> None:
    """Give actionable diagnostics for a missing required column."""
    with pytest.raises(ValueError, match="avg_temp"):
        prepare(raw.drop(columns=c.TEMP))


def test_temporal_folds() -> None:
    """Keep each year on only one side of each expanding fold."""
    years = pd.Series([2004, 2001, 2002, 2003, 2005] * 2)
    for train, valid in year_folds(years):
        assert years.iloc[train].max() < years.iloc[valid].min()
