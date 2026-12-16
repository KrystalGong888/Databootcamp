"""USPS Package Services. Run with streamlit run app.py."""

from pathlib import Path
import pandas as pd
import streamlit as st
from src.review import review_results

root = Path(__file__).resolve().parent
data = pd.read_csv(root / "results/test_rankings.csv")
st.set_page_config(page_title="Postal Review Lab", layout="wide")
st.caption("DATA BOOTCAMP   /   USPS PACKAGE SERVICES   /   FY2026")
view = st.radio("Explore", ["Review list", "Model insights", "Project report"],
                horizontal=True, label_visibility="collapsed")

if view == "Review list":
    st.header("Which districts need a review?")
    st.write("Choose a list of districts to call. How many will fall below 96.5% on-time delivery?")
    a, b, c = st.columns(3)
    quarter = a.selectbox("Target quarter", [3, 4], format_func=lambda q: f"FY2026 Q{q}")
    method = b.selectbox("Ranking method", data.method.unique())
    k = c.slider("Districts to review", 1, 50, 10)
    show = st.checkbox("Show actual outcomes", value=True)

    period = data[data.fiscal_quarter == quarter]
    rows = period[period.method == method]
    selected = rows[rows["rank"] <= k]
    if show:
        stats = review_results(rows, k)
        a, b, c, d = st.columns(4)
        a.metric("Cases found", f"{stats['hits']} / {rows.below.sum()}")
        b.metric("Gain", f"{stats['gain']:.1%}")
        c.metric("Precision", f"{stats['precision']:.1%}")
        d.metric("Lift vs. random", f"{stats['lift']:.2f}×")
        st.write(f"The list caught **{stats['new_hits']} of {rows.new_drop.sum()} new drops** from at or above 96.5% to below it.")

    fields = ["rank", "district", "area", "lag1"]
    if method != "Prior rate":
        fields.append("score")
    if show:
        fields += ["on_time_pct", "below", "new_drop"]
    table = selected[fields].rename(columns={
        "rank": "Rank", "district": "District", "area": "Area", "lag1": "Prior %",
        "score": "Risk score", "on_time_pct": "Actual %", "below": "Below 96.5%",
        "new_drop": "New drop"
    })
    st.dataframe(table.round(3), hide_index=True)
    st.caption("The benchmark takes the lowest prior rates. Models take the highest scores. Ties go in alphabetical order.")
    st.caption("To save this list, use Download as CSV in the table toolbar.")

    if show:
        st.subheader("Same quarter, same budget")
        comparison = {}
        for name, group in period.groupby("method", sort=False):
            comparison[name] = review_results(group, k)
        results = pd.DataFrame(comparison).T
        results.columns = ["Reviews", "Hits", "New drops found", "Precision %", "Gain %", "Lift"]
        results["Precision %"] = (100 * results["Precision %"]).round(1)
        results["Gain %"] = (100 * results["Gain %"]).round(1)
        st.dataframe(results.round(2))
        st.write("**Gain** measures the share of all shortfalls found. **Precision** measures the share of calls that found one. **Lift** divides precision by this quarter’s shortfall rate.")
        missed = rows[rows.new_drop & (rows["rank"] > k)]
        st.write("**New drops outside the list**")
        if missed.empty:
            st.write("The list includes all districts that just fell below 96.5%.")
        else:
            for _, row in missed.iterrows():
                st.write(f"{row.district} (rank {row['rank']}) fell from {row.lag1:.1f}% to {row.on_time_pct:.1f}%.")
    st.caption("Historical exercise using the preceding published report. Ten calls per quarter is a planning assumption.")

elif view == "Model insights":
    st.header("How did the tree make its decision?")
    st.write("Choose a district to follow the two decisions in our fitted tree.")
    a, b = st.columns(2)
    quarter = a.selectbox("Target quarter", [3, 4], format_func=lambda q: f"FY2026 Q{q}")
    period = data[data.fiscal_quarter == quarter]
    districts = sorted(period.district.unique())
    example = "New York 2" if quarter == 3 else "Indiana"
    district = b.selectbox("District", districts, index=districts.index(example), key=f"district_{quarter}")
    ranks = period[period.district == district].set_index("method")
    row = ranks.loc["Decision tree"]
    st.write(f"**1. Same quarter last year**  {row.lag4:.1f}%")
    # Follow the two splits from the tree in Notebook 02.
    if row.lag4 <= 95.45:
        st.write("The rate was at or below 95.45%. Follow the left branch.")
        st.write(f"**2. Recent change**  {row.lag2:.1f}% to {row.lag1:.1f}% ({row.change:+.1f} percentage points).")
        if row.change <= -0.45:
            st.write("The rate fell by at least 0.45 points. Follow the left branch.")
        else:
            st.write("The decline rule was not met. Follow the right branch.")
    else:
        st.write("The rate was above 95.45%. Follow the right branch.")
        branch = "left" if quarter <= 3 else "right"
        st.write(f"**2. Target quarter**  Q{quarter}. The tree separates Q1–Q3 from Q4. Follow the {branch} branch.")
    st.write(f"**Tree score**  {row.score:.3f}. In this leaf, {row.score:.1%} of training records fell below the cutoff.")
    st.image(str(root / "figures/tree.png"))
    st.caption("Each box shows training counts in the order [met cutoff, below cutoff].")
    st.subheader(f"{district} in FY2026 Q{quarter}")
    st.write(f"The actual rate was **{row.on_time_pct:.1f}%**. A review requires a rank of ten or better under our original budget.")
    st.dataframe(ranks[["rank"]].rename(columns={"rank": "Rank out of 50"}))

    st.subheader("What did the random forest use?")
    st.image(str(root / "figures/importance.png"))
    st.write("The year-ago rate and fiscal quarter were the two strongest signals. This chart describes the separate forest model. It cannot identify what caused local delays.")

else:
    report = (root / "REPORT.md").read_text(encoding="utf-8")
    for paragraph in report.split("\n\n"):
        if paragraph.startswith("!["):
            image_path = paragraph.split("](")[1].split(")")[0]
            st.image(str(root / image_path))
        else:
            st.markdown(paragraph)

st.markdown("[USPS quarterly reports](https://about.usps.com/what/performance/service-performance/)")
