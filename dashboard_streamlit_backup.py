

import streamlit as st
import pandas as pd

# Configure the dashboard
st.set_page_config(
    page_title="Groundwater Monitoring Dashboard",
    page_icon="💧",
    layout="wide"
)

# Custom dashboard styling
st.markdown("""
<style>
    .block-container {
        padding-top: 1.8rem;
        padding-bottom: 2rem;
    }

    h1 {
        color: #147D75;
    }

    [data-testid="stMetric"] {
        background-color: rgba(20, 125, 117, 0.08);
        padding: 16px;
        border-radius: 12px;
    }

    div[data-testid="stSidebar"] {
        background-color: rgba(20, 125, 117, 0.05);
    }
</style>
""", unsafe_allow_html=True)


# Load the cleaned groundwater dataset
@st.cache_data
def load_data():
    return pd.read_csv("data/groundwater_cleaned.csv")


# Load station monitoring priorities
@st.cache_data
def load_priority_data():
    return pd.read_csv("data/groundwater_priority_results.csv")


@st.cache_data
def load_cluster_data():
    return pd.read_csv("data/groundwater_cluster_results.csv")
@st.cache_data
def load_evaluation_data():
    return pd.read_csv("data/clustering_evaluation.csv")
@st.cache_data
def load_population_data():
    return pd.read_csv("data/population_aware_priority.csv")

df = load_data()
st.markdown("""
<style>
    [data-testid="stSidebar"] {
        display: block !important;
        visibility: visible !important;
        width: 250px !important;
        min-width: 250px !important;
    }
</style>
""", unsafe_allow_html=True)


# Sidebar navigation
st.sidebar.title("💧 Groundwater Monitor")
st.sidebar.write("Tamil Nadu | PDS Mini Project")

page = st.sidebar.radio(
    "Navigate to",
    [
        "Overview",
        "District Analysis",
        "Monitoring Priorities",
        "Machine Learning Analysis",
        "Population Exposure Analysis"
    ]
)


# Common dashboard heading
st.title("💧 Tamil Nadu Groundwater Monitoring")
st.subheader("Water Quality Analysis and Monitoring Prioritisation")

st.write(
    "Explore groundwater measurements, analyse district-level "
    "water-quality patterns, and identify stations that may "
    "need closer investigation."
)


# PAGE 1: OVERVIEW
if page == "Overview":

    st.header("📌 Dataset Overview")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Total Observations", len(df))

    with col2:
        st.metric("Unique Stations", df["Station"].nunique())

    with col3:
        st.metric("Districts Covered", df["District"].nunique())

    st.divider()

    st.header("📋 Groundwater Data Preview")

    st.write(
        "The table below displays the first 10 records "
        "from the cleaned groundwater dataset."
    )

    st.dataframe(
        df.head(10),
        use_container_width=True,
        hide_index=True
    )

    st.info(
        "Use the sidebar to explore district-level water quality "
        "and station monitoring priorities."
    )


# PAGE 2: DISTRICT ANALYSIS
elif page == "District Analysis":

    st.header("📊 District-wise Groundwater Analysis")

    districts = sorted(df["District"].dropna().unique())

    selected_district = st.selectbox(
        "Select a district",
        districts
    )

    filtered_df = df[df["District"] == selected_district]

    st.write(f"### Analysis for {selected_district}")

    ph_column = "Potential of Hydrogen (pH)"
    ec_column = "Electric Conductivity (I 1/4 S/cm)"

    col1, col2 = st.columns(2)

    with col1:
        average_ph = filtered_df[ph_column].mean()

        st.metric(
            "Average Groundwater pH",
            f"{average_ph:.2f}"
        )

    with col2:
        average_ec = filtered_df[ec_column].mean()

        if pd.notna(average_ec):
            st.metric(
                "Average Electrical Conductivity",
                f"{average_ec:.2f}"
            )
        else:
            st.metric("Average Electrical Conductivity", "N/A")

    st.subheader("Groundwater pH by Station")

    st.bar_chart(
        filtered_df.set_index("Station")[ph_column],
        y_label="pH",
        x_label="Station"
    )

    st.divider()

    st.subheader("⚡ Electrical Conductivity by District")

    district_ec = (
        df.groupby("District")[ec_column]
        .mean()
        .dropna()
        .sort_values(ascending=False)
    )

    top_10_ec = district_ec.head(10).sort_values()

    st.bar_chart(
        top_10_ec,
        x_label="Average Electrical Conductivity",
        y_label="District"
    )

    st.caption(
        "Electrical conductivity units should be verified against "
        "the original dataset metadata before interpreting values."
    )


# PAGE 3: MONITORING PRIORITIES
elif page == "Monitoring Priorities":

    st.header("🎯 Groundwater Monitoring Priorities")

    priority_df = load_priority_data()

    st.write(
        "These scores help identify stations for further investigation "
        "using repeated observations and selected water-quality "
        "exceedances."
    )

    st.warning(
        "Priority scores are preliminary screening indicators. "
        "They do not independently establish that groundwater "
        "is unsafe or confirm long-term contamination."
    )

    # Display the top 10 stations
    top_10 = (
        priority_df.sort_values(
            by="Priority_Score",
            ascending=False
        )
        .head(10)
    )

    st.subheader("Top 10 Stations for Further Investigation")

    st.dataframe(
        top_10,
        use_container_width=True,
        hide_index=True
    )

    # Visualise priority scores
    st.subheader("Station Priority Score Comparison")

    chart_data = (
        top_10.sort_values("Priority_Score")
        .set_index("Station")[["Priority_Score"]]
    )

    st.bar_chart(
        chart_data,
        x_label="Station",
        y_label="Priority Score"
    )

    st.caption(
        "The current scoring formula uses demonstration weights "
        "and does not yet include population exposure."
    )



# PAGE 4: MACHINE LEARNING ANALYSIS
elif page == "Machine Learning Analysis":
    evaluation_df = load_evaluation_data()

    st.header("🤖 Machine Learning Analysis")
    st.write(
        "K-Means clustering groups groundwater observations "
        "according to similarities in five water-quality parameters."
    )

    cluster_df = load_cluster_data()

    # Cluster size summary
    st.subheader("Observations in Each Cluster")

    cluster_counts = (
        cluster_df["Cluster"]
        .value_counts()
        .sort_index()
    )

    col1, col2, col3 = st.columns(3)

    for i, col in enumerate([col1, col2, col3]):
        with col:
            count = int(cluster_counts.get(i, 0))
            st.metric(f"Cluster {i}", count)

    # Cluster size chart
    st.subheader("Cluster Distribution")

    chart_data = cluster_counts.rename_axis("Cluster").to_frame(
        name="Observations"
    )

    st.bar_chart(
        chart_data,
        x_label="Cluster",
        y_label="Number of Observations"
    )

    # Filter by cluster
    st.subheader("Explore Cluster Observations")

    selected_cluster = st.selectbox(
        "Select a cluster",
        sorted(cluster_df["Cluster"].unique())
    )

    filtered_clusters = cluster_df[
        cluster_df["Cluster"] == selected_cluster
    ]

    st.write(
        f"Observations in Cluster {selected_cluster}: "
        f"{len(filtered_clusters)}"
    )

    st.dataframe(
        filtered_clusters,
        use_container_width=True,
        hide_index=True
    )

    # Average parameter values
    st.subheader("Average Water Quality by Cluster")

    parameter_columns = [
        "Potential of Hydrogen (pH)",
        "Electric Conductivity (I 1/4 S/cm)",
        "Total Hardness (mgCaCO3/L)",
        "Chloride (mg/L)",
        "Sulphate (mg/L)"
    ]

    cluster_means = (
        cluster_df.groupby("Cluster")[parameter_columns]
        .mean()
        .round(2)
    )

    st.dataframe(
        cluster_means,
        use_container_width=True
    )

    st.caption(
        "Clusters represent patterns in the selected measurements. "
        "They are exploratory groups, not official groundwater "
        "safety classifications."
    )
    st.subheader("Clustering Evaluation")

    st.write("Comparison of different cluster counts using the Silhouette Score.")

    st.dataframe(evaluation_df, use_container_width=True)
    st.subheader("Silhouette Score Comparison")

    st.bar_chart(
    evaluation_df,
    x="Number_of_Clusters",
    y="Silhouette_Score"
    )

    st.subheader("Interpretation of Clustering Results")

    st.write("""
- K=2 achieved the highest Silhouette Score (0.5060),
  indicating better cluster separation among the tested values.
- K=3 was retained for exploratory analysis because it
  provides an additional group that helps identify observations
  with particularly high EC and chloride values.
- Cluster 2 contains a smaller group of observations with
  comparatively elevated water-quality measurements.
- These clusters are exploratory patterns and do not represent
  official drinking-water safety classifications.
""")

elif page == "Population Exposure Analysis":

    population_df = load_population_data()

    st.title("Population Exposure Analysis")
        # Summary Metrics

    top_priority = population_df.loc[
        population_df["Population_Aware_Index"].idxmax()
    ]

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "Districts Analysed",
            population_df["District"].nunique()
        )

    with col2:
        st.metric(
            "Highest Priority District",
            top_priority["District"]
        )

    with col3:
        st.metric(
            "Highest Priority Index",
            f'{top_priority["Population_Aware_Index"]:.2f}'
        )

    st.write(
        "This analysis combines district-level groundwater "
        "quality observations with projected population data "
        "to identify areas requiring monitoring attention."
    )

    st.subheader("District Population-Aware Priority")

    st.dataframe(
        population_df[
            [
                "District",
                "Population_2021",
                "Concern_Rate",
                "Population_Aware_Index",
                "Total_Observations",
                "Data_Support"
            ]
        ],
        use_container_width=True
    )
        # Top 10 Districts by Population-Aware Priority

    st.subheader("Top 10 Population-Aware Priority Districts")

    top_10 = population_df.nlargest(
        10, "Population_Aware_Index"
    ).sort_values("Population_Aware_Index")

    st.bar_chart(
        top_10,
        x="District",
        y="Population_Aware_Index",
        horizontal=True
    )
        # District Data Support Analysis

    st.subheader("Groundwater Data Support")

    support_counts = (
        population_df["Data_Support"]
        .value_counts()
        .reindex(["High", "Moderate", "Limited"], fill_value=0)
    )

    st.bar_chart(
        support_counts
    )

    st.write("Data support classification:")

    st.dataframe(
        population_df[
            ["District", "Total_Observations", "Data_Support"]
        ].sort_values("Total_Observations", ascending=False),
        use_container_width=True,
        hide_index=True
    )
        # Interpretation of Population-Aware Analysis

    st.subheader("Interpretation of Results")

    st.write("""
    - Chennai has the highest Population-Aware Priority Index,
      reflecting its large projected population and groundwater
      concern rate.
    - Vellore also has a high priority index due to its high
      groundwater concern rate and population.
    - Some districts have high groundwater concern rates but
      lower population-aware indices because their projected
      populations are smaller.
    - Districts with fewer observations require additional
      groundwater monitoring before drawing strong conclusions.
    """)

    st.subheader("Important Limitations")

    st.info("""
    - Population figures are 2021 projections based on
      2011 Census district boundaries, not actual 2021 Census counts.
    - District population is used as a proxy for potential exposure.
    - The analysis does not identify the actual number of people
      consuming groundwater from monitored stations.
    - Priority scores are preliminary screening indicators,
      not official health-risk classifications.
    """)
# Footer
st.divider()

st.caption(
    "Python for Data Science Mini Project | "
    "Tamil Nadu Groundwater Monitoring"
)



