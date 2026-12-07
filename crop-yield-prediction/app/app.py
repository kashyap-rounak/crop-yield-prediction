"""India-first Streamlit interface to the global yield model."""

import pandas as pd
import streamlit as st

from src import config as c
from src.predict import load_model, predict

st.set_page_config(
    page_title="India crop yield prediction", page_icon="🌾", layout="wide"
)
st.title("India crop yield prediction")


@st.cache_resource(max_entries=1)
def cached_model(revision: int) -> dict:
    """Load the model once per artifact revision.

    Args:
        revision: File modification timestamp used for cache invalidation.
    Returns:
        Fitted global pipeline and historical observations.
    """
    return load_model()


try:
    bundle = cached_model(c.MODEL.stat().st_mtime_ns)
except FileNotFoundError:
    st.info(
        "Place yield_df.csv in the configured raw data folder, then run python -m src.train."
    )
    st.stop()

history = bundle["history"]
year = bundle["year"]
st.caption(
    f"One-year yield estimate for {year} · {bundle['metadata']['selected_model']} trained on "
    f"{history.Area.nunique()} countries through {year - 1}"
)
countries = sorted(history.Area.unique())
with st.container(horizontal=True):
    area = st.selectbox(
        "Country",
        countries,
        index=countries.index(c.FOCUS_COUNTRY) if c.FOCUS_COUNTRY in countries else 0,
    )
    crops = sorted(history.loc[history.Area.eq(area), "Item"].unique())
    item = st.selectbox(
        "Crop", crops, index=crops.index("Rice, paddy") if "Rice, paddy" in crops else 0
    )
local = history.loc[history.Area.eq(area) & history.Item.eq(item)].set_index("Year")[
    c.TARGET
]
defaults = bundle["defaults"].loc[(area, item)]
with st.form(f"conditions_{area}_{item}", border=True):
    st.subheader("Growing conditions")
    st.caption(
        "Starting values are historical medians for the selected country and crop."
    )
    inputs = {}
    with st.container(horizontal=True):
        for key, label in [
            (c.RAIN, "Annual rainfall (mm)"),
            (c.PEST, "Annual national pesticide use (tonnes)"),
            (c.TEMP, "Average temperature (°C)"),
        ]:
            inputs[key] = st.number_input(
                label,
                value=float(defaults[key]) if pd.notna(defaults[key]) else None,
                min_value=None if key == c.TEMP else 0.0,
                format="%.2f",
            )
    submitted = st.form_submit_button("Predict yield", type="primary")

if submitted:
    try:
        estimate = predict({"Area": area, "Item": item, **inputs}, bundle=bundle)
    except ValueError as error:
        st.error(str(error))
    else:
        with st.container(horizontal=True):
            st.metric(f"{year} predicted yield", f"{estimate:,.0f} hg/ha", border=True)
            st.metric(
                "Metric tons per hectare",
                f"{estimate / c.HG_PER_TONNE:,.2f} t/ha",
                border=True,
            )

st.subheader(f"{item} yield over time")
chart = local.rename(area).to_frame()
if area == c.FOCUS_COUNTRY:
    world = history.loc[history.Item.eq(item)].groupby("Year")[c.TARGET].mean()
    chart = chart.join(world.rename("Global country mean"), how="outer")
    st.caption(
        "The global series gives each reporting country equal weight, including India."
    )
chart = chart.reindex(range(int(chart.index.min()), int(chart.index.max()) + 1))
chart.index = chart.index.astype(str)
st.line_chart(
    chart / c.HG_PER_TONNE,
    x_label="Harvest year",
    y_label="Observed yield (t/ha)",
    color=["#207351", "#a46620"] if len(chart.columns) == 2 else "#207351",
    alt=f"Historical {item} yield in {area}"
    + (" and the global average" if area == c.FOCUS_COUNTRY else ""),
)
