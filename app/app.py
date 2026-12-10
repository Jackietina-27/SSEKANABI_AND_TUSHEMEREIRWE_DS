"""Decision-support prototype for the District Agricultural Officer.

Part C question 4: user inputs, prediction output, recommendation panel.

Run from the repository root:
    streamlit run app/app.py

Loads the recommended model saved by train_ml.py. Nothing is trained here -
the app is a consumer of the artefacts, which is what makes it reproducible.
"""

from __future__ import annotations

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

# src/ must be importable: the saved model is an instance of
# stat_model.GammaGLMModel or a scikit-learn Pipeline built from features.py.
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import config  # noqa: E402
import features as F  # noqa: E402

st.set_page_config(
    page_title="Uganda Staple Food Price Advisor",
    page_icon="chart_with_upwards_trend",
    layout="wide",
)


# ---------------------------------------------------------------------------
# Loading (cached: the model and panel are read once per session)
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading the recommended model...")
def load_model():
    path = config.RECOMMENDED_MODEL_PKL
    if not path.exists():
        return None, None
    model = joblib.load(path)
    kind = "pipeline" if hasattr(model, "named_steps") else "glm"
    return model, kind


@st.cache_data(show_spinner="Loading the price panel...")
def load_panel() -> pd.DataFrame:
    frame = F.build_feature_frame(verbose=False)
    frame["date"] = pd.to_datetime(frame["date"])
    return frame


@st.cache_data
def load_themes() -> pd.DataFrame | None:
    path = config.DATA_PROCESSED / "commodity_text_features.csv"
    return pd.read_csv(path) if path.exists() else None


@st.cache_data
def load_scorecard() -> dict:
    """The evaluated accuracy of the model this app serves.

    The limitations panel used to say "several hundred shillings", which is
    true and useless. These numbers come from evaluate.py, on a hold-out the
    model never saw. If the file is missing the app says so rather than
    inventing a figure.
    """
    path = config.DATA_PROCESSED / "final_comparison.csv"
    if not path.exists():
        return {}
    table = pd.read_csv(path).set_index("model")
    def pick(fragment: str) -> dict:
        match = [i for i in table.index if fragment in i]
        return dict(table.loc[match[0]]) if match else {}
    card = {
        "recommended": pick("RECOMMENDED"),
        "persistence": pick("persistence"),
        "ml": pick("Machine learning"),
    }
    stat = config.DATA_PROCESSED / "stat_results.json"
    if stat.exists():
        import json
        block = json.loads(stat.read_text(encoding="utf-8"))
        card["holdout"] = block.get("data", {})
        card["intervals"] = block.get("prediction_intervals", {})
    return card


model, model_kind = load_model()
if model is None:
    st.error(
        f"No model found at `{config.RECOMMENDED_MODEL_PKL.name}`. "
        "Run `python src/train_stat.py` and `python src/train_ml.py` first."
    )
    st.stop()

panel = load_panel()
themes = load_themes()

# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.title("Uganda Staple Food Price Advisor")
st.caption(
    "Decision support for a District Agricultural Officer. "
    "DSC8203 Data Science Lifecycle prototype - not an operational service."
)

latest = panel["date"].max()
col_a, col_b, col_c, col_d = st.columns(4)
col_a.metric("Markets monitored", f"{panel['market'].nunique()}")
col_b.metric("Commodities", f"{panel['commodity'].nunique()}")
col_c.metric("Observations", f"{len(panel):,}")
col_d.metric("Data as of", latest.strftime("%b %Y"))

# ---------------------------------------------------------------------------
# Inputs (Part C q4a)
# ---------------------------------------------------------------------------
st.sidebar.header("1. Describe the situation")

commodity = st.sidebar.selectbox(
    "Commodity", sorted(panel["commodity"].unique()),
    index=sorted(panel["commodity"].unique()).index("Maize (white)")
    if "Maize (white)" in set(panel["commodity"]) else 0,
)

markets_for_commodity = sorted(
    panel.loc[panel["commodity"] == commodity, "market"].unique()
)
market = st.sidebar.selectbox("Market", markets_for_commodity)

subset = panel[(panel["commodity"] == commodity) & (panel["market"] == market)]
price_types = sorted(subset["pricetype"].unique()) or ["Retail"]
price_type = st.sidebar.selectbox("Price type", price_types)

subset = subset[subset["pricetype"] == price_type].sort_values("date")

# The model is one step ahead by construction: lag1 is the last observed
# price and t is incremented by one. The selector therefore defaults to the
# month that actually follows this series' last observation, and any other
# choice is labelled a seasonal what-if rather than a forecast - changing it
# moves only the month and season terms, not the lags.
series_last = pd.Timestamp(subset["date"].iloc[-1])
next_month_ts = series_last + pd.offsets.MonthBegin(1)
month = st.sidebar.selectbox(
    "Month being forecast",
    list(range(1, 13)),
    index=int(next_month_ts.month) - 1,
    format_func=lambda m: pd.Timestamp(2026, m, 1).strftime("%B"),
)
is_one_step = month == int(next_month_ts.month)

default_last = float(subset["price"].iloc[-1]) if len(subset) else 2000.0
last_price = st.sidebar.number_input(
    "Last observed price (UGX)",
    min_value=10.0, max_value=200_000.0,
    value=float(round(default_last)), step=50.0,
    help="The most recent price recorded in this market for this commodity.",
)

st.sidebar.markdown("---")
st.sidebar.caption(
    f"Model: `{config.RECOMMENDED_MODEL_PKL.name}`  \n"
    f"Type: {model_kind}  \n"
    f"Seed: {config.RANDOM_SEED}"
)

if subset.empty:
    st.warning(
        "No history for that market and commodity combination, so the "
        "lag features cannot be built. Choose another combination."
    )
    st.stop()

# ---------------------------------------------------------------------------
# Build one prediction row, reusing the training-time feature definitions
# ---------------------------------------------------------------------------
template = subset.iloc[-1].copy()
row = template.to_dict()

history = subset["price"].to_numpy()
row["price_lag1"] = last_price
row["price_lag2"] = history[-1] if len(history) >= 1 else last_price
row["price_lag3"] = history[-2] if len(history) >= 2 else last_price
row["price_lag12"] = history[-11] if len(history) >= 11 else np.nan
recent = [last_price] + list(history[-2:][::-1])
row["price_roll3"] = float(np.mean(recent[:3]))
row["price_mom_lag1"] = row["price_lag1"] / row["price_lag2"] - 1
row["price_yoy_lag1"] = (
    row["price_lag1"] / row["price_lag12"] - 1
    if row["price_lag12"] and not pd.isna(row["price_lag12"]) else np.nan
)
row["month"] = month

from clean import MONTH_TO_SEASON  # noqa: E402

row["season"] = MONTH_TO_SEASON.get(month, template["season"])
row["year"] = int(latest.year)
row["t"] = float(template["t"]) + 1
row["t_years"] = row["t"] / 12.0
row["log_lag1"] = float(np.log(row["price_lag1"]))
row["log_roll3"] = float(np.log(row["price_roll3"]))
row["months_since_series_start"] = float(template["months_since_series_start"]) + 1

commodity_median = panel.loc[panel["commodity"] == commodity, "price"].median()
row["commodity_median_lag1"] = commodity_median
row["price_vs_commodity_lag1"] = row["price_lag1"] / commodity_median

input_row = pd.DataFrame([row])

# ---------------------------------------------------------------------------
# Predict (Part C q4b)
# ---------------------------------------------------------------------------
try:
    if model_kind == "pipeline":
        columns = F.feature_columns()
        prediction = float(model.predict(input_row[columns])[0])
        lower = upper = None
    else:
        mean, lo, hi = model.predict_interval(input_row, level=0.90, n_sims=400)
        prediction, lower, upper = float(mean[0]), float(lo[0]), float(hi[0])
except Exception as exc:  # noqa: BLE001
    st.error(f"Prediction failed: {type(exc).__name__}: {exc}")
    st.stop()

change = prediction / last_price - 1

left, right = st.columns([3, 2])

with left:
    st.subheader("2. Forecast")
    m1, m2, m3 = st.columns(3)
    m1.metric("Last observed", f"{last_price:,.0f} UGX")
    m2.metric(
        ("Forecast, " if is_one_step else "What-if, ")
        + pd.Timestamp(2026, month, 1).strftime("%B"),
        f"{prediction:,.0f} UGX",
        f"{change:+.1%}",
    )
    if not is_one_step:
        st.warning(
            f"**This is a seasonal what-if, not a "
            f"{pd.Timestamp(2026, month, 1).strftime('%B')} forecast.** This "
            f"series was last observed in "
            f"{series_last.strftime('%B %Y')}, so the model can only forecast "
            f"{next_month_ts.strftime('%B')}. Changing the month moves the "
            f"month and season terms while the lagged prices stay at the last "
            f"observation, which answers *what would this price be in a "
            f"{pd.Timestamp(2026, month, 1).strftime('%B')}-like season* - not "
            f"what it will be then."
        )
    if lower is not None:
        m3.metric("90% interval", f"{lower:,.0f} - {upper:,.0f}")
    else:
        m3.metric("90% interval", "not available")
        st.caption(
            "The recommended model is a machine learning pipeline, which gives "
            "a point forecast only. The Gamma GLM supplies calibrated intervals; "
            "see the report."
        )

    chart = subset[["date", "price"]].set_index("date").tail(36)
    chart = chart.rename(columns={"price": "Observed price (UGX)"})
    st.line_chart(chart, height=260)
    st.caption(f"Last 36 months observed in {market} for {commodity}.")

# ---------------------------------------------------------------------------
# Recommendation panel (Part C q4c)
# ---------------------------------------------------------------------------
with right:
    st.subheader("3. Recommendation")

    if change > 0.05:
        st.success("**Advise holding stock where storage allows.**")
        action = (
            f"The model expects {commodity} in {market} to rise about "
            f"{change:.0%} to roughly {prediction:,.0f} UGX. Farmers who can "
            f"store safely for a month may capture that rise."
        )
    elif change < -0.05:
        st.warning("**Advise selling sooner rather than later.**")
        action = (
            f"The model expects a fall of about {abs(change):.0%} to roughly "
            f"{prediction:,.0f} UGX. Holding stock is likely to lose value, "
            f"and storage costs would add to that."
        )
    else:
        st.info("**No strong timing signal. Advise on storage cost instead.**")
        action = (
            f"The forecast is within 5% of today's price "
            f"({prediction:,.0f} UGX). Timing is unlikely to be the deciding "
            f"factor; storage losses and cash needs matter more."
        )
    st.write(action)

    st.markdown("**What is driving this forecast**")
    drivers = [
        f"Last month's price ({last_price:,.0f} UGX) is the dominant input - "
        f"price persistence is the strongest single signal in the data.",
        f"Season: {str(row['season']).replace('_', ' ')} in "
        f"{template['region']} region.",
        f"This market's price sits at "
        f"{row['price_vs_commodity_lag1']:.2f}x the national median for "
        f"{commodity}.",
    ]
    for item in drivers:
        st.markdown(f"- {item}")

    if themes is not None and commodity in set(themes["commodity"]):
        trow = themes[themes["commodity"] == commodity].iloc[0]
        if trow["n_docs"] > 0:
            share_cols = [c for c in themes.columns if c.startswith("theme_")]
            dominant = max(share_cols, key=lambda c: trow[c])
            st.markdown("**Context from the literature**")
            st.caption(
                f"{int(trow['n_docs'])} documents in the corpus mention "
                f"{commodity}. Their dominant theme is "
                f"`{dominant}` ({trow[dominant]:.0%} of those documents)."
            )

    if bool(template.get("is_settlement", False)):
        st.warning(
            "**This is a refugee settlement market.** Settlement prices are "
            "markedly more volatile and less predictable than host-community "
            "markets. Treat this forecast with more caution than the headline "
            "accuracy suggests."
        )

# ---------------------------------------------------------------------------
# Honest limitations - the app must not imply more than the model supports
# ---------------------------------------------------------------------------
card = load_scorecard()
settlement_pct = float(panel["is_settlement"].mean() * 100)

if card.get("recommended"):
    rec, pers = card["recommended"], card["persistence"]
    gain = (1 - rec["MAE"] / pers["MAE"]) * 100
    holdout = card.get("holdout", {})
    cover = card.get("intervals", {})
    accuracy_text = (
        f"On a hold-out of {holdout.get('test_rows', 0):,} observations from "
        f"{holdout.get('test_period', ['?', '?'])[0]} to "
        f"{holdout.get('test_period', ['?', '?'])[1]}, which the model never "
        f"saw during training, mean absolute error is "
        f"**{rec['MAE']:,.0f} UGX** ({rec['MAPE_pct']:.1f}% of price) against "
        f"**{pers['MAE']:,.0f} UGX** for simply quoting last month's price. "
        f"That is an improvement of **{gain:.1f}%** over a baseline that is "
        f"already strong for food prices, so decisions worth less than that "
        f"margin should not be automated here. Median absolute error is only "
        f"{rec['median_AE']:,.0f} UGX, so the mean is carried by a minority "
        f"of large misses rather than by typical months."
    )
    if cover:
        accuracy_text += (
            f" The {cover['level']:.0%} intervals achieved "
            f"{cover['empirical_coverage']:.1%} coverage on that hold-out, so "
            f"they are close to honest but slightly too narrow."
        )
else:
    accuracy_text = (
        "**Accuracy has not been measured in this copy of the project.** "
        "`data/processed/final_comparison.csv` is missing - run "
        "`python src/evaluate.py`. No figure is quoted here rather than a "
        "guessed one."
    )

if model_kind == "pipeline":
    extrapolation_text = (
        "This is a tree-based model, and trees predict only within the price "
        "range they were trained on. During a rapid inflation episode the "
        "forecast will tend to be too low, exactly when accuracy matters most."
    )
else:
    extrapolation_text = (
        "This is a Gamma GLM with a log link, so it extrapolates "
        "multiplicatively rather than flattening at the edge of the training "
        "range - but it extrapolates a trend estimated on history, so a break "
        "in that trend (a currency shock, an export ban) will be followed "
        "slowly rather than anticipated. The log link also keeps every "
        "prediction positive, which a linear model would not."
    )

st.markdown("---")
with st.expander("Accuracy, limitations and how this is monitored"):
    st.markdown(
        f"""
**Accuracy.** {accuracy_text}

**This forecast cannot see:** rainfall, transport and fuel costs, harvest
calendars, border closures, or market arrivals. A shock in any of those will
not be anticipated.

**Coverage bias.** Only {panel['market'].nunique()} markets are monitored and
{settlement_pct:.0f}% of the modelled panel comes from refugee settlement
markets. Remote rural markets are not represented, and results should not be
presented as if they were.

**Extrapolation.** {extrapolation_text}

**Monitoring.** Rolling 3-month error against the persistence baseline, PSI on
the main inputs, and interval coverage. The model is retrained quarterly, or
sooner if error exceeds the baseline for two consecutive months.

**Ethics.** A price forecast given only to traders weakens farmers' bargaining
position. Any real deployment must reach farmer groups and the district office
at the same time, in plain language.
"""
    )
    st.caption(
        "Data: WFP VAM via HDX, licensed CC BY-IGO. "
        "Text corpus: World Bank Documents & Reports and Europe PMC."
    )
