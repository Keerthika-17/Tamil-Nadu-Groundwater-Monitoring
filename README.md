# Tamil Nadu Groundwater Monitoring — Flask Dashboard

A Flask-based web application for the Python for Data Science mini project. It presents the supplied groundwater analysis through five sections:

1. Overview
2. District Analysis
3. Monitoring Priorities
4. Machine Learning Analysis
5. Population Exposure Analysis

## 1. Requirements

- Python 3.10 or newer
- pip
- Internet connection for Google Fonts and Chart.js CDN (the Flask application itself runs locally)

## 2. Setup on Windows

Open this folder in VS Code. In the VS Code terminal, run:

```powershell
python -m venv venv
venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If you already have a Python virtual environment, you can activate and reuse it instead.

## 3. Run the website

```powershell
python app.py
```

Open this address in your browser:

http://127.0.0.1:5000

Stop the local server with `Ctrl + C` in the terminal.

## 4. Project structure

```text
Tamil_Nadu_Groundwater_Flask/
│
├── app.py
├── requirements.txt
├── dashboard_streamlit_backup.py
├── abstract.pdf
│
├── data/
│   ├── groundwater_cleaned.csv
│   ├── groundwater_priority_results.csv
│   ├── groundwater_cluster_results.csv
│   ├── clustering_evaluation.csv
│   ├── district_population.csv
│   ├── groundwater_population_merged.csv
│   ├── population_aware_priority.csv
│   └── tamilnadu_groundwater.csv
│
├── templates/
│   ├── base.html
│   ├── overview.html
│   ├── district.html
│   ├── priorities.html
│   ├── machine_learning.html
│   ├── population.html
│   └── error.html
│
├── static/
│   ├── css/style.css
│   ├── js/dashboard.js
│   └── figures/
│
└── analysis/
    ├── inspect_data.py
    └── model compare/
```

## 5. Notes about interpretation

- Water-quality threshold flags are preliminary screening indicators and are not official declarations that water is unsafe.
- The station priority score uses the demonstration weights documented in the analysis workflow.
- K=2 has the highest silhouette score among the tested values; K=3 is retained for exploratory interpretation of an additional small cluster.
- Population values in the supplied project data are 2021 projections based on 2011 Census district boundaries. They are not actual 2021 Census counts.
- Population is used as a district-level proxy for potential exposure. The project does not measure actual household groundwater consumption or the number of people exposed.
- District data-support bands (High: 20+, Moderate: 10–19, Limited: below 10 observations) are project-defined categories, not formal statistical confidence levels.
- Electrical conductivity units should be checked against the original dataset metadata before making unit-specific claims.

## 6. Existing Streamlit work

The original `dashboard_streamlit_backup.py` is preserved as a backup. The Flask application is the new website entry point; run `python app.py`, not Streamlit.
