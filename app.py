import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
from io import BytesIO

st.set_page_config(
    page_title="ADSSU | Learning Resource Analytics",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ADSSU-inspired green, gold, and cream palette
GREEN = "#006B3C"
DARK_GREEN = "#004B2A"
GOLD = "#D6A629"
PALE_GREEN = "#EAF5EE"
PALE_GOLD = "#FFF6D9"

RESOURCES = {
    "Printed_Textbooks": "Printed Textbooks",
    "Printed_Modules": "Printed Modules",
    "PDF_Modules": "PDF Modules",
    "E_Books": "E-books",
    "Online_Articles": "Online Articles",
    "Video_Lessons": "Video Lessons",
    "Online_Learning_Platforms": "Online Learning Platforms",
    "Digital_Presentations": "Digital Presentations",
}
DIMENSIONS = ["Usage", "Preference", "Importance", "Accessibility"]
RATING_COLUMNS = [f"{resource}_{dimension}" for resource in RESOURCES for dimension in DIMENSIONS]

st.markdown("""
<style>
    .stApp { background: #FAFCFA; }
    [data-testid="stSidebar"] { background: linear-gradient(180deg, #EAF5EE 0%, #F7FBF8 100%); }
    .main-header {
        background: linear-gradient(105deg, #004B2A 0%, #00713F 72%, #0B5A35 100%);
        color: white; padding: 22px 26px; border-radius: 14px;
        border-bottom: 7px solid #D6A629; margin-bottom: 16px;
    }
    .main-header h1 { color: white; margin: 0; font-size: 30px; }
    .main-header p { color: #F4F7F4; margin: 5px 0 0 0; font-size: 15px; }
    .metric-card {
        background: white; border: 1px solid #DCE9DF; border-left: 5px solid #006B3C;
        padding: 13px 16px; border-radius: 11px; min-height: 90px;
    }
    .metric-label { color: #52635A; font-size: 13px; }
    .metric-value { color: #004B2A; font-size: 27px; font-weight: 750; }
    .section-title { color: #005B34; font-weight: 700; font-size: 19px; }
    .small-note { color: #65736A; font-size: 12px; }
    div[data-testid="stTabs"] button[aria-selected="true"] {
        color: #006B3C; border-bottom-color: #D6A629;
    }
    .warning-note { background: #FFF6D9; padding: 10px 13px; border-radius: 8px; border-left: 4px solid #D6A629; }
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="main-header">
  <h1>Agusan del Sur State University</h1>
  <p>Student Learning Resource Analytics Dashboard &nbsp; | &nbsp; Smarter Insights. Better Decisions.</p>
</div>
""", unsafe_allow_html=True)

@st.cache_data
def load_data(uploaded_file):
    if uploaded_file is not None:
        return pd.read_csv(uploaded_file)
    return pd.read_csv("ADSSU_Learning_Resource_SIMULATED_Sample_Dataset.csv")

uploaded = st.sidebar.file_uploader("Upload survey dataset (CSV)", type=["csv"])
try:
    df = load_data(uploaded)
except Exception as exc:
    st.error(f"Unable to load the dataset: {exc}")
    st.stop()

missing_cols = [c for c in RATING_COLUMNS if c not in df.columns]
required_meta = ["Respondent_Code", "College", "Program", "Year_Level"]
missing_meta = [c for c in required_meta if c not in df.columns]
if missing_cols or missing_meta:
    st.error("The CSV does not match the expected survey structure.")
    if missing_meta: st.write("Missing respondent fields:", missing_meta)
    if missing_cols: st.write("Missing rating fields:", missing_cols[:10], "..." if len(missing_cols) > 10 else "")
    st.stop()

# Convert rating fields to numeric and validate range
for col in RATING_COLUMNS:
    df[col] = pd.to_numeric(df[col], errors="coerce")
valid_mask = df[RATING_COLUMNS].notna().any(axis=1)
df = df.loc[valid_mask].copy()
for col in RATING_COLUMNS:
    df[col] = df[col].where(df[col].between(1, 5))

st.sidebar.markdown("### Dashboard Filters")
college_options = ["All Colleges"] + sorted(df["College"].dropna().astype(str).unique().tolist())
selected_college = st.sidebar.selectbox("College", college_options)
working = df.copy()
if selected_college != "All Colleges":
    working = working[working["College"].astype(str) == selected_college]

program_options = ["All Programs"] + sorted(working["Program"].dropna().astype(str).unique().tolist())
selected_program = st.sidebar.selectbox("Program", program_options)
if selected_program != "All Programs":
    working = working[working["Program"].astype(str) == selected_program]

year_options = ["All Year Levels"] + sorted(
    working["Year_Level"].dropna().astype(str).unique().tolist(),
    key=lambda x: (int(x.split()[0]) if x.split()[0].isdigit() else 99, x)
)
selected_year = st.sidebar.selectbox("Year Level", year_options)
if selected_year != "All Year Levels":
    working = working[working["Year_Level"].astype(str) == selected_year]

resource_options = ["All Resources"] + [RESOURCES[r] for r in RESOURCES]
selected_resource = st.sidebar.selectbox("Learning Resource", resource_options)
dimension_options = ["All Dimensions"] + DIMENSIONS
selected_dimension = st.sidebar.selectbox("Resource Dimension", dimension_options)
if st.sidebar.button("↻ Reset filters", use_container_width=True):
    st.rerun()

if working.empty:
    st.warning("No records match the selected filters.")
    st.stop()

# Prepare clustering on currently filtered records, but only valid selected numerical features.
candidate_features = [c for c in RATING_COLUMNS if working[c].notna().sum() >= max(5, int(0.5 * len(working)))]
if len(candidate_features) < 2:
    st.warning("There are not enough complete numerical features for clustering under the current filters.")
    st.stop()

cluster_data = working[candidate_features].copy()
cluster_data = cluster_data.fillna(cluster_data.median())
scaler = StandardScaler()
scaled = scaler.fit_transform(cluster_data)

max_k = min(6, len(working) - 1)
k_values = list(range(2, max(2, max_k) + 1)) if len(working) >= 3 else []
scores = {}
inertias = {}
if k_values:
    for k in k_values:
        model = KMeans(n_clusters=k, init="k-means++", n_init=10, random_state=42)
        labels = model.fit_predict(scaled)
        inertias[k] = float(model.inertia_)
        if len(set(labels)) > 1 and len(working) > k:
            scores[k] = float(silhouette_score(scaled, labels))
best_k = max(scores, key=scores.get) if scores else 2
# Use silhouette as a practical starting point; show both diagnostics for review.
kmeans = KMeans(n_clusters=best_k, init="k-means++", n_init=10, random_state=42)
working["Cluster"] = kmeans.fit_predict(scaled) + 1
working["Cluster"] = working["Cluster"].astype(str).map(lambda x: f"Cluster {x}")

# Build resource-level long table
long_rows = []
for key, label in RESOURCES.items():
    for dimension in DIMENSIONS:
        col = f"{key}_{dimension}"
        long_rows.append({
            "Resource_Key": key, "Learning Resource": label, "Dimension": dimension,
            "Average Rating": working[col].mean()
        })
resource_summary = pd.DataFrame(long_rows)

# KPI row
k1, k2, k3, k4 = st.columns(4)
metrics = [
    (k1, "Valid Responses", f"{len(working):,}"),
    (k2, "Colleges Represented", f"{working['College'].nunique():,}"),
    (k3, "Learning Resources", "8"),
    (k4, "Rating Data Completeness", f"{working[RATING_COLUMNS].notna().mean().mean()*100:.1f}%"),
]
for col, label, value in metrics:
    with col:
        st.markdown(f'<div class="metric-card"><div class="metric-label">{label}</div><div class="metric-value">{value}</div></div>', unsafe_allow_html=True)

st.caption("Filters apply to the displayed summaries and the clustering analysis. Use actual survey responses for final research findings.")

tabs = st.tabs(["Data Exploration", "Data Mining Analysis", "Interactive Visualization", "Interpretation & Insights", "Decision Support", "Reporting"])

with tabs[0]:
    st.subheader("Data Exploration")
    c1, c2 = st.columns(2)
    with c1:
        dist = working["College"].value_counts().rename_axis("College").reset_index(name="Respondents")
        fig = px.pie(dist, names="College", values="Respondents", hole=0.55, title="Respondent Distribution by College")
        fig.update_layout(margin=dict(t=50,b=10,l=10,r=10), legend_title="")
        st.plotly_chart(fig, use_container_width=True)
    with c2:
        year_dist = working["Year_Level"].value_counts().rename_axis("Year Level").reset_index(name="Respondents")
        fig = px.bar(year_dist, x="Year Level", y="Respondents", color_discrete_sequence=[GREEN], title="Respondents by Year Level")
        fig.update_layout(margin=dict(t=50,b=10,l=10,r=10))
        st.plotly_chart(fig, use_container_width=True)
    st.markdown("**Survey data preview**")
    st.dataframe(working[required_meta + RATING_COLUMNS[:8]].head(20), use_container_width=True)
    st.caption("Respondent codes are used for record organization only and are excluded from clustering.")

with tabs[1]:
    st.subheader("Data Mining Analysis — K-Means Clustering")
    c1, c2 = st.columns(2)
    with c1:
        if inertias:
            elbow_df = pd.DataFrame({"K": list(inertias.keys()), "WCSS / Inertia": list(inertias.values())})
            fig = px.line(elbow_df, x="K", y="WCSS / Inertia", markers=True, title="Elbow Method")
            fig.update_traces(line_color=GREEN, marker_color=GOLD)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("More records are needed to calculate the Elbow Method.")
    with c2:
        if scores:
            sil_df = pd.DataFrame({"K": list(scores.keys()), "Silhouette Score": list(scores.values())})
            fig = px.bar(sil_df, x="K", y="Silhouette Score", title="Silhouette Score by K", color_discrete_sequence=[GREEN])
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Silhouette scores are unavailable for the current filtered data.")
    cluster_counts = working["Cluster"].value_counts().rename_axis("Cluster").reset_index(name="Students")
    c3, c4 = st.columns(2)
    with c3:
        st.markdown("**Cluster distribution**")
        st.dataframe(cluster_counts, use_container_width=True, hide_index=True)
    with c4:
        st.metric("Selected K for displayed grouping", best_k)
        st.write("Candidate K values are compared using Elbow and Silhouette diagnostics. Review interpretability and cluster sizes before accepting a final solution.")
    profile = working.groupby("Cluster")[candidate_features].mean().T
    profile.index = [x.replace("_", " ") for x in profile.index]
    st.markdown("**Cluster profile (mean rating, 1–5)**")
    st.dataframe(profile.round(2), use_container_width=True)

with tabs[2]:
    st.subheader("Interactive Visualization")
    selected_resources = list(RESOURCES.items())
    if selected_resource != "All Resources":
        selected_resources = [(k,v) for k,v in RESOURCES.items() if v == selected_resource]
    if selected_dimension != "All Dimensions":
        dims = [selected_dimension]
    else:
        dims = DIMENSIONS
    plot_rows = []
    for key, label in selected_resources:
        for dim in dims:
            plot_rows.append({"Learning Resource": label, "Dimension": dim, "Average Rating": working[f"{key}_{dim}"].mean()})
    plot_df = pd.DataFrame(plot_rows)
    fig = px.bar(plot_df, x="Learning Resource", y="Average Rating", color="Dimension", barmode="group",
                 range_y=[0,5], title="Average Learning Resource Ratings (1–5)")
    fig.update_layout(margin=dict(t=50,b=80), xaxis_tickangle=-25)
    st.plotly_chart(fig, use_container_width=True)

    cluster_dim = working.groupby("Cluster")[candidate_features].mean().mean(axis=1).reset_index(name="Average Rating")
    fig = px.bar(cluster_dim, x="Cluster", y="Average Rating", color="Cluster", range_y=[0,5],
                 title="Overall Mean Rating by Cluster")
    st.plotly_chart(fig, use_container_width=True)

with tabs[3]:
    st.subheader("Interpretation & Insights")
    averages = working[[f"{r}_{d}" for r in RESOURCES for d in DIMENSIONS]].mean()
    usage_means = {RESOURCES[r]: working[f"{r}_Usage"].mean() for r in RESOURCES}
    access_means = {RESOURCES[r]: working[f"{r}_Accessibility"].mean() for r in RESOURCES}
    top_usage = max(usage_means, key=usage_means.get)
    low_access = min(access_means, key=access_means.get)
    st.markdown(f"- Highest average usage in the current selection: **{top_usage}** ({usage_means[top_usage]:.2f}/5).")
    st.markdown(f"- Lowest average perceived accessibility in the current selection: **{low_access}** ({access_means[low_access]:.2f}/5).")
    st.markdown(f"- The displayed clustering solution contains **{working['Cluster'].nunique()} groups**. Review each cluster profile before assigning descriptive labels.")
    st.markdown('<div class="warning-note">These are automatically generated descriptive observations. They are not proof of actual inventory shortages or institutional performance.</div>', unsafe_allow_html=True)

with tabs[4]:
    st.subheader("Decision Support")
    gap_rows = []
    for key, label in RESOURCES.items():
        importance = working[f"{key}_Importance"].mean()
        accessibility = working[f"{key}_Accessibility"].mean()
        gap_rows.append({"Learning Resource": label, "Importance": importance, "Accessibility": accessibility,
                         "Perceived Gap": importance-accessibility})
    gap_df = pd.DataFrame(gap_rows).sort_values("Perceived Gap", ascending=False)
    fig = px.bar(gap_df, x="Perceived Gap", y="Learning Resource", orientation="h",
                 title="Perceived Accessibility Gap (Importance − Accessibility)",
                 color="Perceived Gap", color_continuous_scale=["#A8D5B5", "#D6A629", "#006B3C"])
    st.plotly_chart(fig, use_container_width=True)
    st.dataframe(gap_df.round(2), use_container_width=True, hide_index=True)
    st.markdown("**Suggested review points**")
    positive = gap_df[gap_df["Perceived Gap"] > 0].head(3)
    if positive.empty:
        st.write("- No positive average gap is shown in the current selection.")
    else:
        for _, row in positive.iterrows():
            st.write(f"- Further assess student access to **{row['Learning Resource']}** (perceived gap: {row['Perceived Gap']:.2f}).")
    st.caption("A positive gap indicates perceived importance exceeds perceived accessibility. It does not independently confirm a shortage.")

with tabs[5]:
    st.subheader("Reporting")
    st.write("Download filtered summaries for review. Reports reflect the currently selected filters.")
    report = working[required_meta + RATING_COLUMNS].copy()
    csv_bytes = report.to_csv(index=False).encode("utf-8-sig")
    st.download_button("Download filtered survey data (CSV)", csv_bytes, "adssu_filtered_survey_data.csv", "text/csv")
    gap_csv = gap_df.to_csv(index=False).encode("utf-8-sig")
    st.download_button("Download accessibility gap summary (CSV)", gap_csv, "adssu_accessibility_gap_summary.csv", "text/csv")
    st.markdown("**Current filter summary**")
    st.write({
        "College": selected_college,
        "Program": selected_program,
        "Year Level": selected_year,
        "Learning Resource": selected_resource,
        "Resource Dimension": selected_dimension,
        "Displayed responses": len(working),
    })

st.divider()
st.caption("Agusan del Sur State University | Proposed student learning resource decision-support dashboard")
