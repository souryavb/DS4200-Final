# make_viz1.py: builds Figure 1 (critical violation rate by cuisine) from the raw NYC data.
# Requirements: pip install pandas numpy "altair>=6"
import os
os.makedirs("data", exist_ok=True)

# 1. Load the raw dataset (one row per violation cited)
import os
import urllib.request
import numpy as np
import pandas as pd

RAW_CSV = "DOHMH_New_York_City_Restaurant_Inspection_Results.csv"
# The old ".../rows.csv?accessType=DOWNLOAD" export link now returns HTTP 410, so use the
# Socrata API. It has snake_case column names and ISO dates, so convert to the export format.
RAW_URL = "https://data.cityofnewyork.us/resource/43nn-pn8j.csv?$limit=1000000"
if not os.path.exists(RAW_CSV):   # not uploaded to Colab -> download it from NYC Open Data
    print("Raw file not found - downloading it from NYC Open Data (a few minutes) ...")
    api = pd.read_csv(RAW_URL, dtype=str)
    api.columns = [c.upper().replace("_", " ") for c in api.columns]
    for col in ["INSPECTION DATE", "GRADE DATE", "RECORD DATE"]:
        api[col] = pd.to_datetime(api[col], errors="coerce").dt.strftime("%m/%d/%Y")
    api.to_csv(RAW_CSV, index=False)

raw = pd.read_csv(RAW_CSV, low_memory=False)
print("Raw shape:", raw.shape)
print(raw.columns.tolist())

# 2. Clean: initial inspections, Jan 2024 - Nov 2026, one record per inspection
BOROUGHS = ["Manhattan", "Brooklyn", "Queens", "Bronx", "Staten Island"]
INITIAL = ["Cycle Inspection / Initial Inspection", "Pre-permit (Operational) / Initial Inspection"]

clean = raw.copy()
clean["INSPECTION DATE"] = pd.to_datetime(clean["INSPECTION DATE"], format="%m/%d/%Y", errors="coerce")
clean["ZIPCODE"] = pd.to_numeric(clean["ZIPCODE"], errors="coerce").astype("Int64").astype("string")
keep = (clean["INSPECTION DATE"].between("2024-01-01", "2026-11-30")   # 1900-01-01 = not yet inspected
        & clean["INSPECTION TYPE"].isin(INITIAL)
        & clean["SCORE"].notna()
        & clean["BORO"].isin(BOROUGHS))
violations = clean[keep]                       # still one row per violation

# collapse to one row per restaurant per inspection date
inspections = (violations
               .groupby(["CAMIS", "BORO", "ZIPCODE", "CUISINE DESCRIPTION", "INSPECTION DATE"], dropna=False)
               ["SCORE"].max().reset_index())
inspections["is_A"] = inspections["SCORE"] <= 13   # 0-13 penalty points = grade A
print(f"Cleaned: {len(inspections):,} initial inspections of {inspections['CAMIS'].nunique():,} restaurants, "
      f"{inspections['CUISINE DESCRIPTION'].nunique()} cuisines")

r1 = lambda x: np.floor(x * 10 + 0.5) / 10          # round to 1 decimal (half up)

# Visualization 1: critical violation rate by cuisine (static Altair bar chart)
import altair as alt

# For each inspection: share of its cited violations that are flagged critical.
# Rows flagged "Not Applicable" (and inspections with no violations) are left out.
flag = violations["CRITICAL FLAG"].astype("string").str.strip().str.lower()
flagged = violations[flag.isin(["critical", "not critical"])].assign(is_crit=flag.eq("critical"))
per_insp = (flagged
            .groupby(["CAMIS", "INSPECTION DATE", "CUISINE DESCRIPTION"])["is_crit"].mean()
            .rename("crit_rate").reset_index())
CITY_PCT = float(r1(100 * per_insp["crit_rate"].mean()))     # citywide average across all cuisines

top15 = inspections["CUISINE DESCRIPTION"].value_counts().head(15).index   # same 15 cuisines as the heatmap
crit = (per_insp[per_insp["CUISINE DESCRIPTION"].isin(top15)]
        .groupby("CUISINE DESCRIPTION")
        .agg(crit_rate=("crit_rate", "mean"), inspections=("crit_rate", "size"))
        .reset_index().rename(columns={"CUISINE DESCRIPTION": "cuisine"}))
crit["crit_pct"] = r1(100 * crit["crit_rate"])
crit["vs_city"] = np.where(crit["crit_pct"] > CITY_PCT, "Above citywide average", "At or below citywide average")
crit["label"] = crit["cuisine"] + " (n = " + crit["inspections"].map("{:,}".format) + ")"
crit = crit.drop(columns="crit_rate")
crit.to_csv("data/critical_rate_by_cuisine.csv", index=False)
print(f"Citywide average: {CITY_PCT}% of cited violations are critical")
print(crit.sort_values("crit_pct", ascending=False)[["cuisine", "crit_pct", "inspections"]].to_string(index=False))

y = alt.Y("label:N", title=None, sort=alt.EncodingSortField(field="crit_pct", op="max", order="descending"),
          axis=alt.Axis(labelLimit=320, labelFontSize=12, ticks=False, domain=False))
base = alt.Chart(crit).encode(
    y=y,
    x=alt.X("crit_pct:Q", title="Share of cited violations that are critical (%)",
            scale=alt.Scale(domain=[0, 70])),
)
bars = base.mark_bar(height=18, cornerRadiusEnd=4).encode(
    color=alt.Color("vs_city:N",
                    scale=alt.Scale(domain=["Above citywide average", "At or below citywide average"],
                                    range=["#dc3c3d", "#8f8f8f"]),   # same red/gray as Visualization 5
                    legend=alt.Legend(title=None, orient="top")),
)
values = base.mark_text(align="left", dx=5, fontSize=11, color="#191919").encode(
    text=alt.Text("crit_pct:Q", format=".1f"))
city_line = alt.Chart(pd.DataFrame({"x": [CITY_PCT]})).mark_rule(
    color="#191919", strokeDash=[5, 4], strokeWidth=1.5).encode(x="x:Q")

chart = alt.layer(bars, city_line, values).properties(
    width=480, height=15 * 28,
    title=alt.TitleParams(
        "Which cuisines have the most serious violations?",
        subtitle=["Average share of an inspection's violations flagged critical, 15 most-inspected cuisines, Jan 2024 – Nov 2026.",
                  f"Dashed line = citywide average across all cuisines ({CITY_PCT:.1f}%). n = inspections with at least one violation."],
        anchor="start"),
).configure(
    font="system-ui, -apple-system, Segoe UI, sans-serif",
).configure_axis(
    labelColor="#666666", titleColor="#666666", domainColor="#c2c2c2",
    tickColor="#c2c2c2", gridColor="#e7e7e7", titleFontSize=12,
).configure_view(stroke=None)

chart.save("viz1_critical.json")   # file the website loads (static: no tooltips or selections)
