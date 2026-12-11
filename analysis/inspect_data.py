
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
df = pd.read_csv("data/tamilnadu_groundwater.csv")

print(df.head())

print("Dataset shape:", df.shape)

print("\nColumn names:")
print(df.columns.tolist())

print("\nDataset information:")
df.info()

print("\nMissing values in each column:")
print(df.isnull().sum())

print("\nSampling dates:")
print(df["Data Acquisition Time"].value_counts())

print("\nStations with multiple records:")
station_counts = df["Station"].value_counts()
print(station_counts[station_counts > 1])

print("\nNumber of unique stations:", df["Station"].nunique())
df["Data Acquisition Time"] = pd.to_datetime(
    df["Data Acquisition Time"],
    format="%d-%m-%Y %H:%M",
    errors="coerce"
)

df["Year"] = df["Data Acquisition Time"].dt.year

print("\nRecords by year:")
print(df["Year"].value_counts().sort_index())

print("\nYears sampled for repeated stations:")
repeated = df[df.duplicated("Station", keep=False)]

print(
    repeated.groupby("Station")["Year"]
    .agg(["count", "nunique"])
    .sort_values("nunique", ascending=False)
    .head(15)
)

print("\nColumns that contain at least one value:")
print(df.columns[df.notnull().any()].tolist())

print("\nColumns that are completely empty:")
print(df.columns[df.isnull().all()].tolist())

# Remove columns that are completely empty
df_cleaned = df.dropna(axis=1, how="all")

print("\nOriginal dataset shape:", df.shape)
print("Cleaned dataset shape:", df_cleaned.shape)

print("\nRemaining columns:")
print(df_cleaned.columns.tolist())

# Count missing values in the cleaned dataset
missing_counts = df_cleaned.isnull().sum()

print("\nColumns with missing values:")
print(missing_counts[missing_counts > 0])

print("\nMissing value percentage:")
missing_percentage = (df_cleaned.isnull().mean() * 100).round(2)
print(missing_percentage[missing_percentage > 0])

# Core parameters selected for the main analysis
core_parameters = [
    "Potential of Hydrogen (pH)",
    "Electric Conductivity (I 1/4 S/cm)",
    "Chloride (mg/L)",
    "Sulphate (mg/L)",
    "Total Hardness (mgCaCO3/L)",
    "Calcium (mg/L)",
    "Magnesium (mg/L)",
    "Sodium (mg/L)"
]

# Keep rows with complete core measurements
df_final = df_cleaned.dropna(subset=core_parameters).copy()

print("\nDataset before core cleaning:", df_cleaned.shape)
print("Dataset after core cleaning:", df_final.shape)
print("Rows removed:", len(df_cleaned) - len(df_final))

# Save the cleaned dataset
df_final.to_csv("data/groundwater_cleaned.csv", index=False)

print("\nCleaned dataset saved successfully!")

# Day 4: Exploratory Data Analysis

# Load the cleaned dataset
import pandas as pd

df = pd.read_csv("data/groundwater_cleaned.csv")

print("\nDataset loaded for analysis!")
print("Dataset shape:", df.shape)

print("\nFirst five records:")
print(df.head())

print("\nSummary Statistics:")
print(df.describe())

# Average groundwater pH by district
district_ph = df.groupby("District")[
    "Potential of Hydrogen (pH)"
].mean()

print("\nAverage pH by District:")
print(district_ph.sort_values())

# Plot average pH by district
district_ph.sort_values().plot(
    kind="bar",
    figsize=(12, 6),
    title="Average Groundwater pH by District"
)

plt.xlabel("District")
plt.ylabel("Average pH")
plt.xticks(rotation=75)
plt.tight_layout()
plt.show()

# Day 5: Average electrical conductivity by district

ec_column = "Electric Conductivity (I 1/4 S/cm)"

district_ec = df.groupby("District")[ec_column].mean()

print("\nAverage Electrical Conductivity by District:")
print(district_ec.sort_values(ascending=False))

print("\nTop 5 districts by average EC:")
print(district_ec.sort_values(ascending=False).head(5))

import matplotlib.pyplot as plt

top_5_ec = district_ec.sort_values(ascending=False).head(5)

top_5_ec.sort_values().plot(
    kind="barh",
    figsize=(9, 5),
    title="Top 5 Districts by Average Electrical Conductivity"
)

plt.xlabel("Average Electrical Conductivity")
plt.ylabel("District")
plt.tight_layout()
plt.show()

# Average total hardness by district

hardness_column = "Total Hardness (mgCaCO3/L)"

district_hardness = df.groupby("District")[
    hardness_column
].mean()

print("\nTop 5 Districts by Average Total Hardness:")
print(
    district_hardness
    .sort_values(ascending=False)
    .head(5)
)
# Compare district averages for three parameters

district_comparison = df.groupby("District").agg({
    "Potential of Hydrogen (pH)": "mean",
    "Electric Conductivity (I 1/4 S/cm)": "mean",
    "Total Hardness (mgCaCO3/L)": "mean"
})

print("\nDistrict Groundwater Parameter Comparison:")
print(district_comparison.head(10).round(2))


# Day 6: Correlation Analysis

# Select numerical groundwater parameters
parameters = [
    "Potential of Hydrogen (pH)",
    "Electric Conductivity (I 1/4 S/cm)",
    "Chloride (mg/L)",
    "Sulphate (mg/L)",
    "Total Hardness (mgCaCO3/L)",
    "Calcium (mg/L)",
    "Magnesium (mg/L)",
    "Sodium (mg/L)"
]

# Calculate correlation between parameters
correlation_matrix = df[parameters].corr()

print("\nCorrelation Matrix:")
print(correlation_matrix.round(2))


plt.figure(figsize=(12, 8))

sns.heatmap(
    correlation_matrix,
    annot=True,
    cmap="coolwarm",
    fmt=".2f",
    vmin=-1,
    vmax=1
)

plt.title("Correlation Between Groundwater Parameters")
plt.tight_layout()
plt.show()


# Day 7: Water-Quality Threshold Analysis

# Acceptable reference limits from BIS IS 10500:2012
thresholds = {
    "Total Hardness (mgCaCO3/L)": 200,
    "Chloride (mg/L)": 250,
    "Sulphate (mg/L)": 200
}

# Check whether pH falls outside the acceptable range
ph_column = "Potential of Hydrogen (pH)"

df["pH_Outside_Limit"] = (
    (df[ph_column] < 6.5) |
    (df[ph_column] > 8.5)
)

print("\nWater-Quality Threshold Analysis")
print("--------------------------------")

print(
    "pH observations outside 6.5–8.5:",
    df["pH_Outside_Limit"].sum()
)

# Check each parameter against its acceptable maximum
for column, limit in thresholds.items():
    flag_column = column + "_Above_Limit"

    df[flag_column] = df[column] > limit

    count = df[flag_column].sum()

    print(f"{column} above {limit}: {count}")

# Visualise threshold exceedances

import matplotlib.pyplot as plt

exceedance_counts = {
    "Total Hardness": (df["Total Hardness (mgCaCO3/L)"] > 200).sum(),
    "Chloride": (df["Chloride (mg/L)"] > 250).sum(),
    "Sulphate": (df["Sulphate (mg/L)"] > 200).sum()
}

plt.figure(figsize=(8, 5))

plt.bar(
    exceedance_counts.keys(),
    exceedance_counts.values()
)

plt.title("Groundwater Measurements Above Acceptable Limits")
plt.xlabel("Water-Quality Parameter")
plt.ylabel("Number of Observations")
plt.tight_layout()
plt.show()


# Day 8: Persistence Analysis

# Count how many observations each station has
station_counts = (
    df.groupby("Station")
      .size()
      .sort_values(ascending=False)
)

print("\nTop 10 Stations by Number of Observations:")
print(station_counts.head(10))

# Identify stations with repeated observations
repeated_stations = station_counts[station_counts > 1]

print("\nTotal unique stations:", df["Station"].nunique())
print("Stations with repeated observations:", len(repeated_stations))
print("Stations with only one observation:", (station_counts == 1).sum())


# Count threshold exceedances at each station

df["Hardness_Exceeded"] = (
    df["Total Hardness (mgCaCO3/L)"] > 200
)

df["Chloride_Exceeded"] = (
    df["Chloride (mg/L)"] > 250
)

df["Sulphate_Exceeded"] = (
    df["Sulphate (mg/L)"] > 200
)

# Group by station and count exceedances
station_persistence = df.groupby("Station").agg(
    Observations=("Station", "size"),
    Hardness_Exceedances=("Hardness_Exceeded", "sum"),
    Chloride_Exceedances=("Chloride_Exceeded", "sum"),
    Sulphate_Exceedances=("Sulphate_Exceeded", "sum")
)

# Keep stations with repeated observations
station_persistence = station_persistence[
    station_persistence["Observations"] > 1
]

# Rank stations by hardness exceedances
station_persistence = station_persistence.sort_values(
    by="Hardness_Exceedances",
    ascending=False
)

print("\nRepeated Stations and Their Threshold Exceedances:")
print(station_persistence.head(15))

# Plot the top 5 stations by hardness exceedances

import matplotlib.pyplot as plt

top_stations = station_persistence.sort_values(
    by="Hardness_Exceedances",
    ascending=False
).head(5)

top_stations["Hardness_Exceedances"].sort_values().plot(
    kind="barh",
    figsize=(9, 5),
    title="Top 5 Stations by Repeated Hardness Exceedances"
)

plt.xlabel("Number of Hardness Exceedances")
plt.ylabel("Station")
plt.tight_layout()
plt.show()


# Day 9: Monitoring-Priority Score

# Calculate exceedance rates for each station
station_persistence["Hardness_Rate"] = (
    station_persistence["Hardness_Exceedances"]
    / station_persistence["Observations"]
)

station_persistence["Chloride_Rate"] = (
    station_persistence["Chloride_Exceedances"]
    / station_persistence["Observations"]
)

# Normalise observation counts to a 0–1 scale
max_observations = station_persistence["Observations"].max()

station_persistence["Repeat_Score"] = (
    station_persistence["Observations"] / max_observations
)

# Combine the factors into one score out of 100
station_persistence["Priority_Score"] = 100 * (
    0.50 * station_persistence["Hardness_Rate"]
    + 0.30 * station_persistence["Chloride_Rate"]
    + 0.20 * station_persistence["Repeat_Score"]
)

# Rank stations from highest to lowest priority
station_persistence = station_persistence.sort_values(
    by="Priority_Score",
    ascending=False
)

print("\nTop 10 Groundwater Monitoring Priorities:")
print(
    station_persistence[
        [
            "Observations",
            "Hardness_Exceedances",
            "Chloride_Exceedances",
            "Priority_Score"
        ]
    ].head(10).round(2)
)


# Visualise the top 10 monitoring priorities

import matplotlib.pyplot as plt

top_10_priority = station_persistence.head(10).sort_values(
    by="Priority_Score"
)

top_10_priority["Priority_Score"].plot(
    kind="barh",
    figsize=(10, 6),
    title="Top 10 Groundwater Monitoring Priorities"
)

plt.xlabel("Monitoring-Priority Score (out of 100)")
plt.ylabel("Station")
plt.xlim(0, 100)
plt.tight_layout()
plt.show()


# Save monitoring-priority results

output_columns = [
    "Observations",
    "Hardness_Exceedances",
    "Chloride_Exceedances",
    "Sulphate_Exceedances",
    "Priority_Score"
]

priority_results = station_persistence[output_columns].copy()

priority_results.to_csv(
    "data/groundwater_priority_results.csv",
    index=True,
    index_label="Station"
)

print("\nMonitoring-priority results saved successfully!")
print("File: data/groundwater_priority_results.csv")


# Day 12: Prepare groundwater data for machine learning

import pandas as pd
from sklearn.preprocessing import StandardScaler

# Load the cleaned dataset
df_ml = pd.read_csv("data/groundwater_cleaned.csv")

# Select water-quality parameters
ml_columns = [
    "Potential of Hydrogen (pH)",
    "Electric Conductivity (I 1/4 S/cm)",
    "Total Hardness (mgCaCO3/L)",
    "Chloride (mg/L)",
    "Sulphate (mg/L)"
]

# Create a separate dataset for machine learning
ml_data = df_ml[ml_columns].copy()

# Convert selected columns to numeric if necessary
ml_data = ml_data.apply(pd.to_numeric, errors="coerce")

# Replace infinite values and remove rows with missing selected values
ml_data = ml_data.replace([float("inf"), float("-inf")], float("nan"))
ml_data = ml_data.dropna()

# Standardize the parameters
scaler = StandardScaler()
ml_scaled = scaler.fit_transform(ml_data)

# Display the preparation results
print("\n--- Groundwater ML Data Preparation ---")
print("Original observations:", len(df_ml))
print("Observations available for ML:", len(ml_data))
print("Parameters selected:", len(ml_columns))
print("Scaled data shape:", ml_scaled.shape)
print("\nFirst five standardized observations:")
print(pd.DataFrame(ml_scaled, columns=ml_columns).head())


# Day 12: Apply K-Means clustering

from sklearn.cluster import KMeans

# Create the K-Means model
kmeans = KMeans(
    n_clusters=3,
    random_state=42,
    n_init=10
)

# Fit the model and assign a cluster to each observation
clusters = kmeans.fit_predict(ml_scaled)

# Add cluster labels to the prepared data
ml_results = ml_data.copy()
ml_results["Cluster"] = clusters

# Display cluster information
print("\n--- K-Means Clustering Results ---")
print("\nNumber of observations in each cluster:")
print(ml_results["Cluster"].value_counts().sort_index())

print("\nSample clustered observations:")
print(ml_results.head(10))

print("\nInertia:", round(kmeans.inertia_, 2))


# Day 12: Interpret the groundwater clusters

print("\n--- Average Water Quality by Cluster ---")

cluster_summary = (
    ml_results.groupby("Cluster")[ml_columns]
    .mean()
    .round(2)
)

print(cluster_summary)

print("\n--- Water Quality Exceedances by Cluster ---")

# Preliminary screening thresholds
ml_results["Hardness_Exceedance"] = (
    ml_results["Total Hardness (mgCaCO3/L)"] > 200
)

ml_results["Chloride_Exceedance"] = (
    ml_results["Chloride (mg/L)"] > 250
)

ml_results["Sulphate_Exceedance"] = (
    ml_results["Sulphate (mg/L)"] > 200
)

exceedance_summary = ml_results.groupby("Cluster")[
    [
        "Hardness_Exceedance",
        "Chloride_Exceedance",
        "Sulphate_Exceedance"
    ]
].mean().mul(100).round(1)

print(exceedance_summary)


# Day 12: Visualize cluster characteristics

import matplotlib.pyplot as plt

cluster_summary = ml_results.groupby("Cluster")[ml_columns].mean()

# Plot average values for each parameter separately
for column in ml_columns:
    plt.figure(figsize=(7, 4))

    cluster_summary[column].plot(
        kind="bar",
        title=f"Average {column} by Cluster",
        xlabel="Cluster",
        ylabel=f"Average {column}"
    )

    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.show()


# Day 12: Export machine-learning results

ml_results.to_csv(
    "data/groundwater_cluster_results.csv",
    index=False
)

print("\nCluster results saved successfully!")
print("File: data/groundwater_cluster_results.csv")


# Day 14: Elbow Method for selecting K

from sklearn.cluster import KMeans
import matplotlib.pyplot as plt

# Store inertia values
inertia_values = []

# Test different numbers of clusters
k_values = range(1, 11)

for k in k_values:

    model = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    model.fit(ml_scaled)

    inertia_values.append(model.inertia_)

# Display results
print("\n--- Elbow Method Results ---")

for k, inertia in zip(k_values, inertia_values):
    print(f"K = {k}, Inertia = {inertia:.2f}")

# Plot the elbow curve
plt.figure(figsize=(8, 5))

plt.plot(
    list(k_values),
    inertia_values,
    marker="o"
)

plt.title("Elbow Method for K-Means Clustering")
plt.xlabel("Number of Clusters (K)")
plt.ylabel("Inertia")
plt.xticks(list(k_values))
plt.grid(True)
plt.tight_layout()
plt.show()


# Day 14: Silhouette Score comparison

from sklearn.metrics import silhouette_score

print("\n--- Silhouette Score Comparison ---")

for k in range(2, 7):

    model = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    labels = model.fit_predict(ml_scaled)

    score = silhouette_score(ml_scaled, labels)

    print(f"K = {k}, Silhouette Score = {score:.4f}")

# Day 14: Save clustering evaluation results

evaluation_results = []

for k in range(2, 7):

    model = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    labels = model.fit_predict(ml_scaled)

    score = silhouette_score(ml_scaled, labels)

    evaluation_results.append({
        "Number_of_Clusters": k,
        "Inertia": round(model.inertia_, 2),
        "Silhouette_Score": round(score, 4)
    })

evaluation_df = pd.DataFrame(evaluation_results)

evaluation_df.to_csv(
    "data/clustering_evaluation.csv",
    index=False
)

print("\nClustering evaluation saved successfully!")
print(evaluation_df)
# Population exposure: Check district names

df = pd.read_csv("data/groundwater_cleaned.csv")

print("\nDistricts in CGWB dataset:")
print(sorted(df["District"].dropna().unique()))

# Population Exposure: Create district population dataset

import pandas as pd

population_data = {
    "District": [
        "Ariyalur",
        "Chennai",
        "Coimbatore",
        "Cuddalore",
        "Dharmapuri",
        "Dindigul",
        "Kancheepuram",
        "Kanniyakumari",
        "Karur",
        "Krishnagiri",
        "Nagapattinam",
        "Perambalur",
        "Ramanathapuram",
        "Salem",
        "Theni",
        "Tiruvannamalai",
        "Tiruchirappalli",
        "Tirunelveli",
        "Tiruppur",
        "Tiruvallur",
        "Thoothukudi",
        "Vellore",
        "Viluppuram",
        "Virudhunagar"
    ],

    "Population_Lakhs": [
        7.55, 46.47, 34.58, 26.06, 15.07,
        21.60, 11.66, 18.70, 10.64, 18.80,
        16.16, 5.65, 13.53, 34.82, 12.46,
        24.65, 27.22, 16.65, 24.79, 37.28,
        17.50, 16.14, 20.93, 19.42
    ]
}

# Population Exposure: 2021 district population projections

import pandas as pd

population_data = {
    "District": [
        "Ariyalur", "Chennai", "Coimbatore", "Cuddalore",
        "Dharmapuri", "Dindigul", "Kancheepuram",
        "Kanyakumari", "Karur", "Krishnagiri",
        "Nagapattinam", "Perambalur", "Ramanathapuram",
        "Salem", "Theni", "Tiruvannamalai",
        "Tiruchirappalli", "Tirunelveli", "Tiruppur",
        "Tiruvallur", "Tuticorin", "Vellore",
        "Viluppuram", "Virudhunagar"
    ],

    "Population_2021": [
        799435, 4920731, 3662004, 2759565,
        1595599, 2287156, 4233995, 1980743,
        1127302, 1990566, 1711849, 598564,
        1433239, 3687199, 1319368, 2610238,
        2882906, 3258835, 2625232, 3947924,
        1853462, 4168540, 3662817, 2056867
    ]
}

population_df = pd.DataFrame(population_data)

population_df["Population_Year"] = 2021

population_df.to_csv(
    "data/district_population.csv",
    index=False
)

print("\n2021 Population Dataset Created!")
print(population_df)
print("\nTotal districts:", len(population_df))

# Population Exposure: Merge CGWB and population datasets

import pandas as pd

groundwater_df = pd.read_csv("data/groundwater_cleaned.csv")
population_df = pd.read_csv("data/district_population.csv")

# Standardize district names
groundwater_df["District_Key"] = (
    groundwater_df["District"].str.strip().str.lower()
)

population_df["District_Key"] = (
    population_df["District"].str.strip().str.lower()
)

# Handle spelling variations
groundwater_df["District_Key"] = (
    groundwater_df["District_Key"].replace({
        "thiruvannamalai": "tiruvannamalai"
    })
)

# Merge datasets
merged_df = groundwater_df.merge(
    population_df[["District_Key", "Population_2021"]],
    on="District_Key",
    how="left"
)

# Check matching
print("\nPopulation merge results:")
print("Total groundwater records:", len(merged_df))
print("Matched records:", merged_df["Population_2021"].notna().sum())
print("Unmatched records:", merged_df["Population_2021"].isna().sum())

print("\nUnmatched districts:")
print(
    merged_df.loc[
        merged_df["Population_2021"].isna(),
        "District"
    ].unique()
)

merged_df.to_csv(
    "data/groundwater_population_merged.csv",
    index=False
)
# Population-Aware Groundwater Priority Analysis

import pandas as pd

# Load merged dataset
df = pd.read_csv("data/groundwater_population_merged.csv")

# Convert relevant columns to numeric
quality_columns = [
    "Potential of Hydrogen (pH)",
    "Total Hardness (mgCaCO3/L)",
    "Chloride (mg/L)",
    "Sulphate (mg/L)"
]

for col in quality_columns:
    df[col] = pd.to_numeric(df[col], errors="coerce")

# Identify screening exceedances
df["pH_Flag"] = (
    (df["Potential of Hydrogen (pH)"] < 6.5) |
    (df["Potential of Hydrogen (pH)"] > 8.5)
)

df["Hardness_Flag"] = (
    df["Total Hardness (mgCaCO3/L)"] > 200
)

df["Chloride_Flag"] = (
    df["Chloride (mg/L)"] > 250
)

df["Sulphate_Flag"] = (
    df["Sulphate (mg/L)"] > 200
)

# Any screening exceedance
flag_columns = [
    "pH_Flag",
    "Hardness_Flag",
    "Chloride_Flag",
    "Sulphate_Flag"
]

df["Any_Exceedance"] = df[flag_columns].any(axis=1)

# District-level aggregation
district_summary = df.groupby("District_Key").agg(
    District=("District", "first"),
    Population_2021=("Population_2021", "first"),
    Total_Observations=("District", "count"),
    Concern_Observations=("Any_Exceedance", "sum")
).reset_index()

# Calculate groundwater concern rate
district_summary["Concern_Rate"] = (
    district_summary["Concern_Observations"] /
    district_summary["Total_Observations"]
) * 100

# Calculate population-aware index
district_summary["Population_Weighted_Value"] = (
    district_summary["Population_2021"] *
    district_summary["Concern_Rate"] / 100
)

# Scale index from 0 to 100
maximum = district_summary["Population_Weighted_Value"].max()

district_summary["Population_Aware_Index"] = (
    district_summary["Population_Weighted_Value"] /
    maximum
) * 100

# Sort districts by index
district_summary = district_summary.sort_values(
    "Population_Aware_Index",
    ascending=False
)

# Save results
district_summary.to_csv(
    "data/population_aware_priority.csv",
    index=False
)

print("\nPopulation-Aware Priority Results:")
print(
    district_summary[
        [
            "District",
            "Population_2021",
            "Concern_Rate",
            "Population_Aware_Index"
        ]
    ].to_string(index=False)
)

print("\nPopulation-aware analysis saved successfully!")
# Check observation support for population-aware rankings

print("\nRanking reliability check:")

print(
    district_summary[
        [
            "District",
            "Total_Observations",
            "Concern_Observations",
            "Concern_Rate",
            "Population_Aware_Index"
        ]
    ].to_string(index=False)
)
# Classify district data support

def classify_support(count):
    if count >= 20:
        return "High"
    elif count >= 10:
        return "Moderate"
    else:
        return "Limited"

district_summary["Data_Support"] = (
    district_summary["Total_Observations"]
    .apply(classify_support)
)

print("\nDistrict Data Support:")
print(
    district_summary[
        ["District", "Total_Observations", "Data_Support"]
    ].to_string(index=False)
)

# Save updated results
district_summary.to_csv(
    "data/population_aware_priority.csv",
    index=False
)