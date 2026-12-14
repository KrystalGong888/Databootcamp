"""Replay historical USPS review lists from the executed notebooks."""

from pathlib import Path

import pandas as pd
import streamlit as st

from src.usps import BASELINE, TARGET, load_data, make_examples, pooled_metrics, review_choices

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
st.set_page_config(page_title="USPS district review", page_icon="📬", layout="wide")


def show_table(frame):
    st.dataframe(frame, hide_index=True, width="stretch")


def show_metrics(pairs):
    for column, (label, value) in zip(st.columns(len(pairs)), pairs):
        column.metric(label, value)


def replay():
    data = pd.concat([pd.read_csv(RESULTS / f) for f in
                      ("test_rankings.csv", "patchtst_rankings.csv")], ignore_index=True)
    period = st.sidebar.selectbox("Test period", ["Both quarters", *sorted(data.quarter.unique())])
    if period != "Both quarters":
        data = data[data.quarter == period]
    model = st.sidebar.selectbox("Ranking method", data.model.unique().tolist())
    k = st.sidebar.slider("Reviews per quarter", 1, 50, 10)
    reveal = st.sidebar.toggle("Reveal actual outcomes", value=False)

    ranked = data[data.model == model].copy()
    selected = ranked[ranked["rank"] <= k].copy()
    label = "FY2026 Q3 and Q4" if period == "Both quarters" else period
    st.title("Which districts would you review?")
    st.write(f"**{label}**   ·   {model}   ·   {k} of 50 districts per quarter")
    st.caption("Each list uses the preceding quarter’s published results. Names break score ties.")
    if not reveal:
        st.info("Choose a review list first, then switch on ‘Reveal actual outcomes’ to score it.")
    if reveal:
        comparison = pooled_metrics(data, k).reset_index()
        row = comparison[comparison.model == model].iloc[0]
        n_cases = int(ranked.below_target.sum())
        n_new = int(ranked.new_drop.sum())
        show_metrics([("Cases found", f"{int(row.hits)} / {n_cases}"),
                      ("New drops found", f"{int(row.new_hits)} / {n_new}"),
                      ("Precision", f"{row.precision:.0%}"), ("Lift", f"{row.lift:.2f}×")])
        st.subheader("Same review budget for all methods")
        table = comparison[["model", "hits", "new_hits", "precision", "recall", "lift"]].copy()
        table["precision"] = table.precision.map("{:.1%}".format)
        table["recall"] = table.recall.map("{:.1%}".format)
        table["lift"] = table.lift.map("{:.2f}×".format)
        table.columns = ["Method", "Cases found", "New drops", "Precision", "Recall", "Lift"]
        show_table(table)
        st.caption("Precision measures hits per review. Recall measures the share of cases found. "
                   "Lift compares precision with the below-cutoff share of all districts in the selected period.")
    st.subheader("District review list")
    listing = selected[["quarter", "rank", "district", "previous_rate"]].copy()
    listing.columns = ["Quarter", "Rank", "District", "Previous rate"]
    listing["Previous rate"] = listing["Previous rate"].map("{:.1f}%".format)
    if model == "PatchTST":
        listing["Forecast"] = selected.forecast_pct.map("{:.2f}%".format)
    elif model != BASELINE:
        listing["Risk score"] = selected.score.map("{:.3f}".format)
        st.caption("Classifier scores determine priority. They may be poorly calibrated as probabilities.")
    if reveal:
        listing["Actual rate"] = selected.actual_rate.map("{:.1f}%".format)
        listing["Outcome"] = selected.below_target.map({0: "At or above", 1: "Repeat"})
        listing.loc[selected.new_drop, "Outcome"] = "New drop"
    show_table(listing)
    st.download_button("Download this review list", listing.to_csv(index=False).encode("utf-8"),
                       file_name="usps_review_list.csv", mime="text/csv")
    if reveal:
        missed = ranked[ranked.new_drop & (ranked["rank"] > k)]
        st.subheader("New drops outside the list")
        if missed.empty:
            st.success("This list includes all the new drops in the selected period.")
        else:
            reduced = missed[["quarter", "district", "rank", "previous_rate", "actual_rate"]].copy()
            reduced.columns = ["Quarter", "District", "Rank", "Previous (%)", "Actual (%)"]
            show_table(reduced)


def pilot():
    st.title("What if two slots went to prevention?")
    st.write("The standard list takes the ten lowest prior rates. The alternative first chooses "
             "two districts at or just above 96.5%, then fills eight places by lowest remaining rate.")
    st.warning("Exploratory replay. We proposed this policy after seeing the misses. "
               "The four FY2026 quarters include both validation and test data.")
    fy = make_examples(load_data(ROOT / "data" / "usps_quarterly.csv"))
    fy = fy[fy.fiscal_year == 2026]
    reserve = st.sidebar.toggle("Reserve two of ten slots", value=True)
    label = "Reserve two" if reserve else "Lowest ten"
    frames = [review_choices(g, k=10, reserved=2 if reserve else 0)
              for _, g in fy.groupby("quarter")]
    chosen = pd.concat(frames, ignore_index=True)
    expected = pd.read_csv(RESULTS / "reserved_slots.csv")
    expected = expected[expected.rule == label].set_index("quarter")
    actual = chosen.groupby("quarter")[["below_target", "new_drop"]].sum()
    assert (actual.to_numpy() == expected.loc[actual.index, ["hits", "new_hits"]].to_numpy()).all()
    st.subheader(f"FY2026  ·  {label}")
    show_metrics([("Reviews", len(chosen)),
                  ("Cases found", f"{int(chosen.below_target.sum())} / {int(fy.below_target.sum())}"),
                  ("New drops found", f"{int(chosen.new_drop.sum())} / {int(fy.new_drop.sum())}")])
    table = expected.reset_index()[["quarter", "hits", "new_hits", "new_districts"]].copy()
    table.columns = ["Quarter", "Cases found", "New drops", "Newly below cutoff"]
    show_table(table)
    quarter = st.selectbox("Inspect a quarter", sorted(fy.quarter.unique(), reverse=True))
    review = chosen[chosen.quarter == quarter].copy()
    review["selection"] = review.reserved.map({True: "Reserved", False: "Lowest remaining rate"})
    review["outcome"] = review.below_target.map({0: "At or above", 1: "Repeat"})
    review.loc[review.new_drop, "outcome"] = "New drop"
    view = review[["district", "selection", "previous_rate", "actual_rate", "outcome"]].copy()
    view.columns = ["District", "Selection", "Previous (%)", "Actual (%)", "Outcome"]
    show_table(view)
    st.caption("Each decision uses only the prior percentage and district name. Compare Q1 and Q4 "
               "to see how the reserved slots affect total hits.")


st.sidebar.header("USPS  /  Package Services")
page = st.sidebar.radio("Explore", ["Model comparison", "Reserved slots"])
st.sidebar.caption("Historical replay  ·  FY2026")
if page == "Model comparison":
    replay()
else:
    pilot()
st.divider()
st.caption(f"We screen for district rates below {TARGET}%. A new drop has a prior rate of at least "
           f"{TARGET}%. A repeat was already below. The annual USPS target serves as a common "
           "research threshold. This is a classroom exercise with historical reports.")
st.markdown("[USPS quarterly reports](https://about.usps.com/what/performance/service-performance/)")
