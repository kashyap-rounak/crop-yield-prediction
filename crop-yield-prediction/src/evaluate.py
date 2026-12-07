"""Compare fitted global models on rolling one-year forecasts."""

import json
import logging

import joblib
import matplotlib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline

from src import config as c
from src.preprocessing import annual_yields, load_data

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def scores(actual: pd.Series, predicted: np.ndarray) -> dict:
    """Summarize errors in hg/ha and report sample size.

    Args:
        actual: Observed yields for one slice.
        predicted: Matching predictions.
    Returns:
        Metrics with null for empty slices or undefined R².
    """
    if not len(actual):
        return dict(rows=0, RMSE=None, MAE=None, R2=None)
    return dict(
        rows=len(actual),
        RMSE=float(np.sqrt(mean_squared_error(actual, predicted))),
        MAE=float(mean_absolute_error(actual, predicted)),
        R2=float(r2_score(actual, predicted)) if actual.nunique() > 1 else None,
    )


def _plots(models: dict[str, Pipeline], data: pd.DataFrame) -> None:
    for name, path in c.IMPORTANCE.items():
        pipe = models[name]
        names = pipe["features"]["columns"].get_feature_names_out()
        values = pd.Series(pipe["model"].feature_importances_, index=names).nlargest(12)
        fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
        values.sort_values().plot.barh(ax=ax, color="#367557")
        ax.set(title=f"{name} · top predictors", xlabel="Relative feature importance")
        fig.savefig(path, dpi=150)
        plt.close(fig)

    annual = annual_yields(data)
    india = annual.loc[annual.Area.eq(c.FOCUS_COUNTRY)]
    if india.empty:
        logging.warning("India has no observations for historical plots.")
        return
    trends = india.pivot(index="Year", columns="Item", values=c.TARGET)
    fig, ax = plt.subplots(figsize=(11, 6), layout="constrained")
    trends.plot(ax=ax, marker=".", linewidth=1.4)
    ax.set(title="India · historical yield by crop", ylabel="Yield (hg/ha)")
    ax.legend(loc="upper left", bbox_to_anchor=(1, 1))
    fig.savefig(c.INDIA_TREND, dpi=150)
    plt.close(fig)

    world = annual.groupby(["Year", "Item"])[c.TARGET].mean().unstack()
    crops = list(world.columns)
    fig, axes = plt.subplots(
        (len(crops) + 1) // 2,
        2,
        squeeze=False,
        figsize=(11, 2.5 * ((len(crops) + 1) // 2)),
        layout="constrained",
    )
    for crop, ax in zip(crops, axes.flat):
        ax.plot(world.index, world[crop], color="#686f72", label="Global country mean")
        if crop in trends:
            ax.plot(trends.index, trends[crop], color="#178352", label="India")
        ax.set(title=crop, ylabel="hg/ha", xlabel="Year")
        ax.legend(fontsize=7)
    for ax in list(axes.flat)[len(crops) :]:
        ax.set_visible(False)
    fig.savefig(c.COMPARISON, dpi=150)
    plt.close(fig)


def evaluate(
    models: dict[str, Pipeline], data: pd.DataFrame, cutoff: int, metadata: dict
) -> dict:
    """Write global and India metrics, crop breakdowns and figures.

    Args:
        models: Pipelines fitted exclusively before the test period.
        data: Complete global features and observed yields.
        cutoff: First held-out calendar year.
        metadata: Training and selection details for the report.
    Returns:
        JSON-compatible evaluation report.
    """
    c.RESULTS.mkdir(parents=True, exist_ok=True)
    test = data.loc[data.Year.ge(cutoff)].reset_index(drop=True)
    india = test.Area.eq(c.FOCUS_COUNTRY)
    report = dict(metadata, test_start=cutoff, global_metrics={}, india_metrics={})
    crops = []
    for name, model in models.items():
        pred = model.predict(test[c.FEATURES])
        report["global_metrics"][name] = scores(test[c.TARGET], pred)
        report["india_metrics"][name] = scores(test.loc[india, c.TARGET], pred[india])
        for crop, group in test.loc[india].groupby("Item"):
            crops.append(
                dict(
                    model=name, crop=crop, **scores(group[c.TARGET], pred[group.index])
                )
            )
    for key, path in [
        ("global_metrics", c.GLOBAL_TABLE),
        ("india_metrics", c.INDIA_TABLE),
    ]:
        table = pd.DataFrame.from_dict(report[key], orient="index").rename_axis("model")
        table.to_csv(path)
        logging.info("%s\n%s", key, table.to_string(float_format="{:,.3f}".format))
    pd.DataFrame(crops, columns=["model", "crop", "rows", "RMSE", "MAE", "R2"]).to_csv(
        c.INDIA_CROPS, index=False
    )
    _plots(models, data)
    c.METRICS.write_text(
        json.dumps(report, indent=2, allow_nan=False), encoding="utf-8"
    )
    return report


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    fitted = {name: joblib.load(path) for name, path in c.MODEL_PATHS.items()}
    bundle = joblib.load(c.MODEL)
    frame = load_data()
    import hashlib

    if (
        hashlib.sha256(c.RAW.read_bytes()).hexdigest()
        != bundle["metadata"]["raw_sha256"]
    ):
        raise SystemExit(
            "Raw CSV changed since training. Run python -m src.train first."
        )
    evaluate(fitted, frame, bundle["cutoff"], bundle["metadata"])
