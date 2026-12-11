
from pathlib import Path
from functools import wraps
from io import BytesIO, StringIO
import os
import secrets
from datetime import datetime

import pandas as pd
from flask import (
    Flask, render_template, request, redirect, url_for,
    send_from_directory, send_file, flash, session
)

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
FIGURES_DIR = BASE_DIR / "static" / "figures"

app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY") or secrets.token_hex(32)

# Local demonstration account.
# Change these using environment variables before sharing the application.
OFFICER_USERNAME = os.environ.get("OFFICER_USERNAME", "officer")
OFFICER_PASSWORD = os.environ.get("OFFICER_PASSWORD", "TNwater@2026")

PH_COL = "Potential of Hydrogen (pH)"
EC_COL = "Electric Conductivity (I 1/4 S/cm)"
HARDNESS_COL = "Total Hardness (mgCaCO3/L)"
CHLORIDE_COL = "Chloride (mg/L)"
SULPHATE_COL = "Sulphate (mg/L)"


def read_csv(filename):
    path = DATA_DIR / filename
    if not path.exists():
        raise FileNotFoundError(f"Required data file not found: {path}")
    return pd.read_csv(path)


def safe_float(value, digits=2):
    try:
        number = float(value)
        if pd.isna(number):
            return "N/A"
        return f"{number:,.{digits}f}"
    except (TypeError, ValueError):
        return "N/A"


def login_required(function):
    @wraps(function)
    def decorated_function(*args, **kwargs):
        if not session.get("officer_logged_in"):
            return redirect(url_for("login", next=request.path))
        return function(*args, **kwargs)
    return decorated_function


@app.context_processor
def inject_globals():
    return {
        "project_name": "Tamil Nadu Groundwater Monitoring Portal",
        "current_year": datetime.now().year,
        "logged_in": session.get("officer_logged_in", False),
        "officer_name": session.get("officer_name", "Officer"),
    }


@app.route("/")
def home():
    if session.get("officer_logged_in"):
        return redirect(url_for("overview"))
    return redirect(url_for("login"))


@app.route("/login", methods=["GET", "POST"])
def login():
    if session.get("officer_logged_in"):
        return redirect(url_for("overview"))

    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")

        if (
            secrets.compare_digest(username, OFFICER_USERNAME)
            and secrets.compare_digest(password, OFFICER_PASSWORD)
        ):
            session.clear()
            session["officer_logged_in"] = True
            session["officer_name"] = "Monitoring Officer"
            session.permanent = True

            destination = request.args.get("next", "")
            if not destination.startswith("/") or destination.startswith("//"):
                destination = url_for("overview")

            return redirect(destination)

        flash("Invalid username or password. Please try again.", "warning")

    return render_template("login.html")


@app.route("/logout")
def logout():
    session.clear()
    flash("You have been logged out successfully.", "success")
    return redirect(url_for("login"))


def get_filtered_data():
    df = read_csv("groundwater_cleaned.csv")

    district = request.args.get("district", "").strip()
    year = request.args.get("year", "").strip()
    station = request.args.get("station", "").strip()

    if district and district in df["District"].dropna().unique():
        df = df[df["District"] == district]

    if year:
        try:
            df = df[df["Year"] == int(year)]
        except ValueError:
            pass

    if station:
        df = df[
            df["Station"].astype(str).str.contains(
                station, case=False, na=False
            )
        ]

    return df


@app.route("/overview")
@login_required
def overview():
    df = read_csv("groundwater_cleaned.csv")

    years = sorted(int(x) for x in df["Year"].dropna().unique())
    year_counts = df["Year"].value_counts().sort_index()

    preview_columns = [
        "Station", "District", "Year", PH_COL,
        HARDNESS_COL, CHLORIDE_COL
    ]

    preview = (
        df[preview_columns].head(10)
        .where(pd.notna(df[preview_columns]), None)
        .to_dict("records")
    )

    figures = [
        "avg groundwater pH by district.png",
        "top 5 avg electric conductivity.png",
        "correlation parameters.png",
        "groundwater acceptance.png",
        "priority monitoring.png",
        "elbow chart.png",
        "silhouette_score.png",
        "clustering_comparison.png",
        "boosting_comparison.png",
    ]

    available_figures = [
        name for name in figures if (FIGURES_DIR / name).exists()
    ]

    year_chart = {
        "type": "bar",
        "data": {
            "labels": [str(int(k)) for k in year_counts.index],
            "datasets": [{
                "label": "Observations",
                "data": [int(v) for v in year_counts.values]
            }]
        },
        "options": {
            "plugins": {"legend": {"display": False}},
            "responsive": True,
            "maintainAspectRatio": False
        }
    }

    return render_template(
        "overview.html",
        active="overview",
        total=len(df),
        station_count=df["Station"].nunique(),
        district_count=df["District"].nunique(),
        year_range=f"{min(years)}–{max(years)}" if years else "N/A",
        preview=preview,
        year_chart=year_chart,
        figures=available_figures,
    )


@app.route("/district-analysis")
@login_required
def district_analysis():
    df = read_csv("groundwater_cleaned.csv")
    districts = sorted(df["District"].dropna().unique().tolist())

    selected = request.args.get(
        "district", districts[0] if districts else ""
    )

    if selected not in districts:
        selected = districts[0] if districts else ""

    filtered = df[df["District"] == selected].copy()

    avg_ph = filtered[PH_COL].mean()
    avg_ec = filtered[EC_COL].mean()

    station_rows = (
        filtered.groupby("Station", as_index=False)[PH_COL]
        .mean().sort_values(PH_COL)
    )

    ec_by_district = (
        df.groupby("District")[EC_COL].mean()
        .dropna().sort_values(ascending=False)
        .head(10).sort_values()
    )

    ph_chart = {
        "type": "bar",
        "data": {
            "labels": station_rows["Station"].astype(str).tolist(),
            "datasets": [{
                "label": "Average pH",
                "data": [
                    None if pd.isna(v) else round(float(v), 2)
                    for v in station_rows[PH_COL]
                ]
            }]
        },
        "options": {
            "indexAxis": "y",
            "plugins": {"legend": {"display": False}}
        }
    }

    ec_chart = {
        "type": "bar",
        "data": {
            "labels": ec_by_district.index.astype(str).tolist(),
            "datasets": [{
                "label": "Average EC",
                "data": [round(float(v), 2) for v in ec_by_district.values]
            }]
        },
        "options": {
            "indexAxis": "y",
            "plugins": {"legend": {"display": False}}
        }
    }

    return render_template(
        "district.html",
        active="district",
        districts=districts,
        selected=selected,
        observation_count=len(filtered),
        avg_ph=safe_float(avg_ph),
        avg_ec=safe_float(avg_ec),
        ph_chart=ph_chart,
        ec_chart=ec_chart,
        station_rows=station_rows.to_dict("records"),
    )


@app.route("/monitoring-priorities")
@login_required
def monitoring_priorities():
    priority = read_csv("groundwater_priority_results.csv")

    top = (
        priority.sort_values("Priority_Score", ascending=False)
        .head(10).sort_values("Priority_Score")
    )

    chart = {
        "type": "bar",
        "data": {
            "labels": top["Station"].astype(str).tolist(),
            "datasets": [{
                "label": "Priority score",
                "data": [
                    round(float(v), 2) for v in top["Priority_Score"]
                ]
            }]
        },
        "options": {
            "indexAxis": "y",
            "plugins": {"legend": {"display": False}},
            "scales": {"x": {"min": 0, "max": 100}}
        }
    }

    records = (
        top.sort_values("Priority_Score", ascending=False)
        .to_dict("records")
    )

    return render_template(
        "priorities.html",
        active="priorities",
        total_stations=len(priority),
        top_score=safe_float(priority["Priority_Score"].max()),
        mean_score=safe_float(priority["Priority_Score"].mean()),
        records=records,
        chart=chart,
    )


@app.route("/machine-learning")
@login_required
def machine_learning():
    clusters = read_csv("groundwater_cluster_results.csv")
    evaluation = read_csv("clustering_evaluation.csv")

    cluster_values = sorted(
        int(v) for v in clusters["Cluster"].dropna().unique()
    )

    requested = request.args.get(
        "cluster", str(cluster_values[0] if cluster_values else 0)
    )

    try:
        selected_cluster = int(requested)
    except ValueError:
        selected_cluster = cluster_values[0] if cluster_values else 0

    if selected_cluster not in cluster_values and cluster_values:
        selected_cluster = cluster_values[0]

    filtered = clusters[clusters["Cluster"] == selected_cluster]
    counts = clusters["Cluster"].value_counts().sort_index()

    parameters = [PH_COL, EC_COL, HARDNESS_COL, CHLORIDE_COL, SULPHATE_COL]

    means = clusters.groupby("Cluster")[parameters].mean().round(2)

    mean_labels = [
        "pH", "Electrical conductivity", "Total hardness",
        "Chloride", "Sulphate"
    ]

    means_chart = {
        "type": "bar",
        "data": {
            "labels": mean_labels,
            "datasets": [
                {
                    "label": f"Cluster {int(idx)}",
                    "data": [
                        None if pd.isna(v) else round(float(v), 2)
                        for v in row[parameters].tolist()
                    ]
                }
                for idx, row in means.iterrows()
            ]
        },
        "options": {"plugins": {"legend": {"position": "bottom"}}}
    }

    count_chart = {
        "type": "doughnut",
        "data": {
            "labels": [f"Cluster {int(k)}" for k in counts.index],
            "datasets": [{
                "label": "Observations",
                "data": [int(v) for v in counts.values]
            }]
        }
    }

    silhouette_chart = {
        "type": "line",
        "data": {
            "labels": [
                str(int(v)) for v in evaluation["Number_of_Clusters"]
            ],
            "datasets": [{
                "label": "Silhouette score",
                "data": [
                    round(float(v), 4)
                    for v in evaluation["Silhouette_Score"]
                ],
                "tension": 0.3
            }]
        },
        "options": {"scales": {"y": {"min": 0, "max": 1}}}
    }

    sample = filtered.head(100)
    cluster_records = (
        sample.where(pd.notna(sample), None).to_dict("records")
    )

    return render_template(
        "machine_learning.html",
        active="ml",
        cluster_values=cluster_values,
        selected_cluster=selected_cluster,
        cluster_count=int(counts.get(selected_cluster, 0)),
        total_clusters=len(cluster_values),
        total_observations=len(clusters),
        cluster_records=cluster_records,
        cluster_columns=clusters.columns.tolist(),
        evaluation_records=evaluation.round(4).to_dict("records"),
        mean_records=means.reset_index().to_dict("records"),
        parameter_labels=mean_labels,
        count_chart=count_chart,
        means_chart=means_chart,
        silhouette_chart=silhouette_chart,
    )


@app.route("/population-exposure")
@login_required
def population_exposure():
    population = read_csv("population_aware_priority.csv")
    population = population.sort_values(
        "Population_Aware_Index", ascending=False
    )

    top = population.head(10).sort_values("Population_Aware_Index")
    support_order = ["High", "Moderate", "Limited"]

    support = (
        population["Data_Support"].value_counts()
        .reindex(support_order, fill_value=0)
    )

    top_row = population.iloc[0] if not population.empty else None

    priority_chart = {
        "type": "bar",
        "data": {
            "labels": top["District"].astype(str).tolist(),
            "datasets": [{
                "label": "Population-aware index",
                "data": [
                    round(float(v), 2)
                    for v in top["Population_Aware_Index"]
                ]
            }]
        },
        "options": {
            "indexAxis": "y",
            "plugins": {"legend": {"display": False}},
            "scales": {"x": {"min": 0, "max": 100}}
        }
    }

    support_chart = {
        "type": "doughnut",
        "data": {
            "labels": support.index.tolist(),
            "datasets": [{
                "label": "Districts",
                "data": [int(v) for v in support.values]
            }]
        }
    }

    records = population.round({
        "Concern_Rate": 2,
        "Population_Aware_Index": 2
    }).to_dict("records")

    return render_template(
        "population.html",
        active="population",
        district_count=population["District"].nunique(),
        top_district=top_row["District"] if top_row is not None else "N/A",
        top_index=safe_float(
            top_row["Population_Aware_Index"]
        ) if top_row is not None else "N/A",
        top_population=f"{int(top_row['Population_2021']):,}"
        if top_row is not None else "N/A",
        records=records,
        priority_chart=priority_chart,
        support_chart=support_chart,
    )


# NEW: Visual Analytics - parameter gauges, station comparison and district heatmap
@app.route("/visual-analytics")
@login_required
def visual_analytics():
    df = read_csv("groundwater_cleaned.csv").copy()

    parameters = {
        "pH": PH_COL,
        "EC": EC_COL,
        "Hardness": HARDNESS_COL,
        "Chloride": CHLORIDE_COL,
        "Sulphate": SULPHATE_COL,
    }

    for column in parameters.values():
        df[column] = pd.to_numeric(df[column], errors="coerce")

    # --------------------------------------------------
    # 1. Overall water-quality parameter gauges
    # --------------------------------------------------
    gauge_settings = [
        {
            "key": "pH",
            "label": "Average pH",
            "unit": "pH scale",
            "scale": 14,
            "note": "Screening reference: 6.5–8.5",
        },
        {
            "key": "EC",
            "label": "Average electrical conductivity",
            "unit": "Dataset-relative scale",
            "scale": None,
            "note": "Relative scale; no threshold applied",
        },
        {
            "key": "Hardness",
            "label": "Average total hardness",
            "unit": "mg/L",
            "scale": None,
            "note": "Screening reference: 200 mg/L",
        },
        {
            "key": "Chloride",
            "label": "Average chloride",
            "unit": "mg/L",
            "scale": None,
            "note": "Screening reference: 250 mg/L",
        },
        {
            "key": "Sulphate",
            "label": "Average sulphate",
            "unit": "mg/L",
            "scale": None,
            "note": "Screening reference: 200 mg/L",
        },
    ]

    gauges = []

    for setting in gauge_settings:
        key = setting["key"]
        column = parameters[key]
        average = df[column].mean()

        if key == "pH":
            scale_max = 14.0
        elif key == "EC":
            scale_max = df[column].quantile(0.95)
        elif key == "Hardness":
            scale_max = max(400.0, df[column].quantile(0.95))
        elif key == "Chloride":
            scale_max = max(500.0, df[column].quantile(0.95))
        else:
            scale_max = max(400.0, df[column].quantile(0.95))

        if pd.isna(scale_max) or scale_max <= 0:
            scale_max = 1.0

        percentage = (
            min(100.0, max(0.0, average / scale_max * 100))
            if pd.notna(average) else 0.0
        )

        gauges.append({
            "label": setting["label"],
            "value": safe_float(average),
            "unit": setting["unit"],
            "note": setting["note"],
            "percent": round(percentage, 1),
        })

    # --------------------------------------------------
    # 2. Station comparison data
    # --------------------------------------------------
    station_source = df.copy()

    station_source["Station"] = (
        station_source["Station"].fillna("Unknown").astype(str)
    )
    station_source["District"] = (
        station_source["District"].fillna("Unknown").astype(str)
    )

    station_groups = station_source.groupby(
        ["Station", "District"], dropna=False
    )

    station_data = []

    for (station, district), group in station_groups:
        station_data.append({
            "label": f"{station} — {district}",
            "observations": int(len(group)),
            "pH": (
                round(float(group[PH_COL].mean()), 2)
                if pd.notna(group[PH_COL].mean()) else None
            ),
            "EC": (
                round(float(group[EC_COL].mean()), 2)
                if pd.notna(group[EC_COL].mean()) else None
            ),
            "Hardness": (
                round(float(group[HARDNESS_COL].mean()), 2)
                if pd.notna(group[HARDNESS_COL].mean()) else None
            ),
            "Chloride": (
                round(float(group[CHLORIDE_COL].mean()), 2)
                if pd.notna(group[CHLORIDE_COL].mean()) else None
            ),
            "Sulphate": (
                round(float(group[SULPHATE_COL].mean()), 2)
                if pd.notna(group[SULPHATE_COL].mean()) else None
            ),
        })

    station_data.sort(key=lambda item: item["label"].lower())

    # --------------------------------------------------
    # 3. District-wise concern heatmap
    # --------------------------------------------------
    df["Screening_Concern"] = (
        (df[PH_COL] < 6.5) |
        (df[PH_COL] > 8.5) |
        (df[HARDNESS_COL] > 200) |
        (df[CHLORIDE_COL] > 250) |
        (df[SULPHATE_COL] > 200)
    )

    district_summary = (
        df.groupby("District", dropna=True)
        .agg(
            Observations=("Station", "count"),
            Concern_Observations=("Screening_Concern", "sum")
        )
        .reset_index()
    )

    district_summary["Concern_Rate"] = (
    district_summary["Concern_Observations"] /
    district_summary["Observations"].where(
        district_summary["Observations"] > 0
    ) * 100
    ).fillna(0)

    heatmap_records = []

    for _, row in district_summary.iterrows():
        rate = float(row["Concern_Rate"])

        if rate >= 75:
            level = "very-high"
            label = "Very high"
        elif rate >= 50:
            level = "high"
            label = "High"
        elif rate >= 25:
            level = "moderate"
            label = "Moderate"
        else:
            level = "low"
            label = "Low"

        heatmap_records.append({
            "district": str(row["District"]),
            "observations": int(row["Observations"]),
            "concerns": int(row["Concern_Observations"]),
            "rate": round(rate, 1),
            "level": level,
            "level_label": label,
        })

    heatmap_records.sort(
        key=lambda item: item["rate"], reverse=True
    )

    # --------------------------------------------------
    # 4. Automatic smart insights
    # --------------------------------------------------
    insights = []

    hardness_valid = df[HARDNESS_COL].dropna()
    chloride_valid = df[CHLORIDE_COL].dropna()
    sulphate_valid = df[SULPHATE_COL].dropna()

    if len(hardness_valid):
        hardness_rate = (hardness_valid > 200).mean() * 100
        insights.append({
            "title": "Hardness screening",
            "value": f"{hardness_rate:.1f}%",
            "description": "of valid observations exceed the 200 mg/L project screening threshold.",
            "icon": "activity"
        })

    if len(chloride_valid):
        chloride_rate = (chloride_valid > 250).mean() * 100
        insights.append({
            "title": "Chloride screening",
            "value": f"{chloride_rate:.1f}%",
            "description": "of valid observations exceed the 250 mg/L project screening threshold.",
            "icon": "droplets"
        })

    if len(sulphate_valid):
        sulphate_rate = (sulphate_valid > 200).mean() * 100
        insights.append({
            "title": "Sulphate screening",
            "value": f"{sulphate_rate:.1f}%",
            "description": "of valid observations exceed the 200 mg/L project screening threshold.",
            "icon": "flask-conical"
        })

    if heatmap_records:
        top_district = heatmap_records[0]
        insights.append({
            "title": "Highest district concern rate",
            "value": f"{top_district['rate']:.1f}%",
            "description": f"{top_district['district']} has the highest observed screening concern rate.",
            "icon": "map-pin"
        })

    return render_template(
        "visual_analytics.html",
        active="visual",
        gauges=gauges,
        station_data=station_data,
        heatmap_records=heatmap_records,
        insights=insights,
        district_count=len(heatmap_records),
    )


# NEW: Interactive station and observation explorer
@app.route("/explorer")
@login_required
def explorer():
    full = read_csv("groundwater_cleaned.csv")
    filtered = get_filtered_data()

    districts = sorted(full["District"].dropna().unique().tolist())
    years = sorted(int(y) for y in full["Year"].dropna().unique())

    columns = [
        "Station", "District", "Year", PH_COL,
        EC_COL, HARDNESS_COL, CHLORIDE_COL, SULPHATE_COL
    ]

    records = (
        filtered[columns].head(200)
        .where(pd.notna(filtered[columns].head(200)), None)
        .to_dict("records")
    )

    return render_template(
        "explorer.html",
        active="explorer",
        districts=districts,
        years=years,
        selected_district=request.args.get("district", ""),
        selected_year=request.args.get("year", ""),
        station_search=request.args.get("station", ""),
        total_matches=len(filtered),
        records=records,
        columns=columns,
        preview_limit=min(len(filtered), 200),
    )


# NEW: Download filtered monitoring observations
@app.route("/export-filtered")
@login_required
def export_filtered():
    filtered = get_filtered_data()

    text_buffer = StringIO()
    filtered.to_csv(text_buffer, index=False)

    output = BytesIO(text_buffer.getvalue().encode("utf-8"))
    output.seek(0)

    return send_file(
        output,
        mimetype="text/csv",
        as_attachment=True,
        download_name="groundwater_filtered_observations.csv"
    )

# NEW: Printable monitoring summary

@app.route("/monitoring-report")
@login_required
def monitoring_report():
    full = read_csv("groundwater_cleaned.csv")
    filtered = get_filtered_data()

    districts = sorted(
        full["District"].dropna().unique().tolist()
    )

    years = sorted(
        int(y) for y in full["Year"].dropna().unique()
    )

    district_summary = (
        filtered.groupby("District")
        .agg(
            Observations=("Station", "count"),
            Stations=("Station", "nunique"),
            Average_pH=(PH_COL, "mean"),
            Average_Hardness=(HARDNESS_COL, "mean"),
            Average_Chloride=(CHLORIDE_COL, "mean")
        )
        .reset_index()
        .round(2)
        .to_dict("records")
    )

    return render_template(
        "report.html",
        active="report",
        generated_at=datetime.now().strftime("%d-%m-%Y %H:%M"),
        total_records=len(filtered),
        district_summary=district_summary,
        districts=districts,
        years=years,
        filters={
            "district": request.args.get("district", ""),
            "year": request.args.get("year", ""),
            "station": request.args.get("station", "")
        }
    )


@app.route("/figures/<path:filename>")
@login_required
def figure(filename):
    return send_from_directory(FIGURES_DIR, filename)


@app.route("/download/<path:filename>")
@login_required
def download(filename):
    allowed = {
        "groundwater_cleaned.csv",
        "groundwater_priority_results.csv",
        "groundwater_cluster_results.csv",
        "clustering_evaluation.csv",
        "district_population.csv",
        "groundwater_population_merged.csv",
        "population_aware_priority.csv",
    }

    if filename not in allowed:
        flash("That file is not available for download.", "warning")
        return redirect(url_for("overview"))

    return send_from_directory(DATA_DIR, filename, as_attachment=True)


@app.errorhandler(FileNotFoundError)
def missing_data(error):
    return render_template("error.html", message=str(error)), 500


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
