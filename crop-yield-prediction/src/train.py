"""Tune globally, evaluate on later years, then refit the winner for serving."""

import hashlib
import logging
import os
from tempfile import NamedTemporaryFile

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor

from src import config as c
from src.evaluate import evaluate
from src.preprocessing import annual_yields, encoder, load_data


def year_folds(years: pd.Series) -> list[tuple[np.ndarray, np.ndarray]]:
    """Build expanding-window validation folds keeping entire years together.

    Args:
        years: Year for each row in the development partition.
    Returns:
        Positional train and validation indices.
    """
    unique = np.sort(years.unique())
    if len(unique) <= c.FOLDS:
        raise ValueError(
            "Insufficient development years for chronological cross-validation."
        )
    return [
        (np.flatnonzero(years.isin(unique[a])), np.flatnonzero(years.isin(unique[b])))
        for a, b in TimeSeriesSplit(n_splits=c.FOLDS).split(unique)
    ]


def train() -> None:
    """Fit all three global regressors and persist evaluation and serving artifacts."""
    frame = load_data()
    years = np.sort(frame.Year.unique())
    if len(years) <= c.HOLDOUT + c.FOLDS:
        raise ValueError("Need at least eight distinct years for tuning and holdout.")
    cutoff = int(years[-c.HOLDOUT])
    dev = frame.loc[frame.Year.lt(cutoff)]
    cv = year_folds(dev.Year)
    c.MODELS.mkdir(parents=True, exist_ok=True)
    estimators = {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(
            n_estimators=c.TREE_COUNT, random_state=c.SEED, n_jobs=c.JOBS
        ),
        "XGBoost": XGBRegressor(
            objective="reg:squarederror",
            tree_method="hist",
            n_estimators=c.TREE_COUNT,
            random_state=c.SEED,
            n_jobs=c.JOBS,
        ),
    }
    fitted, tuning = {}, {}
    for name, estimator in estimators.items():
        logging.info("Tuning %s on %d global records before %d", name, len(dev), cutoff)
        pipe = Pipeline(
            [("features", encoder()), ("model", estimator)], memory=str(c.CACHE)
        )
        grid = GridSearchCV(
            pipe,
            c.GRIDS[name],
            scoring="neg_root_mean_squared_error",
            cv=cv,
            error_score="raise",
            n_jobs=1,
        )
        grid.fit(dev[c.FEATURES], dev[c.TARGET])
        fitted[name] = grid.best_estimator_.set_params(memory=None)
        joblib.dump(fitted[name], c.MODEL_PATHS[name], compress=3)
        tuning[name] = {
            "cv_rmse": -float(grid.best_score_),
            "parameters": grid.best_params_,
        }

    best = min(tuning, key=lambda name: tuning[name]["cv_rmse"])
    metadata = dict(
        selected_model=best,
        tuning=tuning,
        train_rows=len(dev),
        train_years=sorted(map(int, dev.Year.unique())),
        test_years=list(map(int, years[-c.HOLDOUT :])),
        raw_sha256=hashlib.sha256(c.RAW.read_bytes()).hexdigest(),
    )
    evaluate(fitted, frame, cutoff, metadata)
    deployed = clone(fitted[best]).fit(frame[c.FEATURES], frame[c.TARGET])
    history = annual_yields(frame)
    defaults = (
        frame.groupby(["Area", "Item"])[c.WEATHER]
        .median()
        .fillna(frame[c.WEATHER].median())
    )
    bundle = dict(
        pipeline=deployed,
        history=history,
        year=int(years[-1]) + 1,
        defaults=defaults,
        cutoff=cutoff,
        metadata=metadata,
    )
    with NamedTemporaryFile(dir=c.MODELS, delete=False) as tmp:
        temp_path = tmp.name
    try:
        joblib.dump(bundle, temp_path, compress=3)
        os.replace(temp_path, c.MODEL)
    finally:
        if os.path.exists(temp_path):
            os.unlink(temp_path)
    logging.info(
        "Saved %s refitted on %d global observations to %s", best, len(frame), c.MODEL
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    train()
