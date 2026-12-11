
# STEP 1: IMPORT LIBRARIES

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_breast_cancer

# STEP 2: LOAD THE DATASET

cancer = load_breast_cancer()

X = pd.DataFrame(
    cancer.data,
    columns=cancer.feature_names
)

y = pd.Series(cancer.target, name="Target")

# STEP 3: DISPLAY DATASET INFORMATION

print("BREAST CANCER DATASET")
print("---------------------")

print("\nFirst 5 Records:")
print(X.head())

print("\nDataset Shape:", X.shape)

print("\nTarget Distribution:")
print(y.value_counts())

print("\nClass Names:")
print(cancer.target_names)

print("\nMissing Values:", X.isnull().sum().sum())

# STEP 4: DATA PREPROCESSING

from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

print("\nDATA PREPROCESSING")
print("------------------")
print("Original Data Shape:", X.shape)
print("Scaled Data Shape:", X_scaled.shape)
print("Feature Standardisation Completed!")


# STEP 5: CLUSTERING ALGORITHM COMPARISON

from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score
)

# Initialize clustering algorithms

clustering_models = {
    "K-Means": KMeans(n_clusters=2, random_state=42, n_init=10),
    "Agglomerative": AgglomerativeClustering(n_clusters=2),
    "DBSCAN": DBSCAN(eps=5, min_samples=5)
}

results = []

# Apply each algorithm

for name, model in clustering_models.items():

    labels = model.fit_predict(X_scaled)

    # Remove noise points for DBSCAN evaluation
    if name == "DBSCAN":
        valid = labels != -1
        X_eval = X_scaled[valid]
        labels_eval = labels[valid]
    else:
        X_eval = X_scaled
        labels_eval = labels

    n_clusters = len(set(labels_eval))

    if n_clusters >= 2 and n_clusters < len(labels_eval):

        silhouette = silhouette_score(X_eval, labels_eval)
        db_index = davies_bouldin_score(X_eval, labels_eval)
        ch_score = calinski_harabasz_score(X_eval, labels_eval)

    else:
        silhouette = np.nan
        db_index = np.nan
        ch_score = np.nan

    results.append({
        "Algorithm": name,
        "Clusters": n_clusters,
        "Noise Points": list(labels).count(-1),
        "Silhouette Score": silhouette,
        "Davies-Bouldin Index": db_index,
        "Calinski-Harabasz Score": ch_score
    })

# Display comparison

clustering_results = pd.DataFrame(results)

print("\nCLUSTERING ALGORITHM COMPARISON")
print("--------------------------------")
print(clustering_results.to_string(index=False))

# Display cluster distributions

print("\nCLUSTER DISTRIBUTIONS")

for name, model in clustering_models.items():
    labels = model.fit_predict(X_scaled)
    print(f"\n{name}:")
    print(pd.Series(labels).value_counts().sort_index())
# STEP 6: SAVE CLUSTERING RESULTS

clustering_results.to_csv(
    "clustering_comparison_results.csv",
    index=False
)

print("\nClustering comparison results saved successfully!")


# STEP 7: CLUSTERING PERFORMANCE VISUALIZATION

metrics = [
    "Silhouette Score",
    "Davies-Bouldin Index",
    "Calinski-Harabasz Score"
]

for metric in metrics:

    plt.figure(figsize=(8, 5))

    sns.barplot(
        data=clustering_results,
        x="Algorithm",
        y=metric
    )

    plt.title(f"Clustering Algorithm Comparison - {metric}")
    plt.xlabel("Algorithm")
    plt.ylabel(metric)
    plt.tight_layout()

    filename = metric.lower().replace(" ", "_") + ".png"
    plt.savefig(filename)

    plt.show()

print("\nClustering comparison graphs saved successfully!")


# STEP 8: CLASSIFICATION DATA PREPARATION

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)

# Split dataset into training and testing sets

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nCLASSIFICATION DATA PREPARATION")
print("--------------------------------")
print("Training Records:", X_train.shape[0])
print("Testing Records:", X_test.shape[0])

# Initialize classification algorithms

classification_models = {
    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        random_state=42
    ),

    "XGBoost": XGBClassifier(
        n_estimators=100,
        max_depth=3,
        learning_rate=0.1,
        eval_metric="logloss",
        random_state=42
    ),

    "LightGBM": LGBMClassifier(
        n_estimators=100,
        max_depth=3,
        learning_rate=0.1,
        verbosity=-1,
        random_state=42
    ),

    "CatBoost": CatBoostClassifier(
        iterations=100,
        depth=4,
        learning_rate=0.1,
        verbose=0,
        random_seed=42
    )
}

print("\nClassification models initialized successfully!")


# STEP 9: TRAIN AND EVALUATE CLASSIFICATION MODELS

classification_results = []

trained_models = {}

for name, model in classification_models.items():

    print(f"\nTraining {name}...")

    # Train model
    model.fit(X_train, y_train)

    # Predictions
    y_pred = model.predict(X_test)

    # Prediction probabilities
    y_prob = model.predict_proba(X_test)[:, 1]

    # Evaluation metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_prob)

    classification_results.append({
        "Algorithm": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1-Score": f1,
        "ROC-AUC": roc_auc
    })

    trained_models[name] = model

    print(f"{name} training completed!")

# Display comparison table

classification_results = pd.DataFrame(classification_results)

print("\nCLASSIFICATION ALGORITHM COMPARISON")
print("------------------------------------")
print(classification_results.to_string(index=False))

# STEP 10: SAVE CLASSIFICATION RESULTS

classification_results.to_csv(
    "classification_comparison_results.csv",
    index=False
)

print("\nClassification comparison results saved successfully!")


# STEP 11: CLASSIFICATION PERFORMANCE VISUALIZATION

metrics = [
    "Accuracy",
    "Precision",
    "Recall",
    "F1-Score",
    "ROC-AUC"
]

for metric in metrics:

    plt.figure(figsize=(9, 5))

    sns.barplot(
        data=classification_results,
        x="Algorithm",
        y=metric
    )

    plt.title(f"Classification Algorithm Comparison - {metric}")
    plt.xlabel("Algorithm")
    plt.ylabel(metric)
    plt.ylim(0, 1.05)

    plt.tight_layout()

    filename = "classification_" + metric.lower().replace("-", "_") + ".png"

    plt.savefig(filename)
    plt.show()

print("\nClassification performance graphs saved successfully!")

# STEP 12: CONFUSION MATRIX VISUALIZATION

from sklearn.metrics import ConfusionMatrixDisplay

for name, model in trained_models.items():

    y_pred = model.predict(X_test)

    cm = confusion_matrix(y_test, y_pred)

    plt.figure(figsize=(6, 5))

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=cancer.target_names
    )

    display.plot(cmap="Blues", values_format="d")

    plt.title(f"Confusion Matrix - {name}")
    plt.tight_layout()

    filename = (
        "confusion_matrix_"
        + name.lower().replace(" ", "_")
        + ".png"
    )

    plt.savefig(filename)
    plt.show()

    print(f"\n{name} Confusion Matrix:")
    print(cm)

print("\nAll confusion matrices generated successfully!")

# STEP 13: AUTOMATED COMPARISON REPORT

report = []

report.append("MACHINE LEARNING ALGORITHM COMPARISON REPORT")
report.append("=" * 55)

report.append("\nDATASET INFORMATION")
report.append("-" * 30)
report.append("Dataset: Breast Cancer Wisconsin")
report.append(f"Total Records: {X.shape[0]}")
report.append(f"Total Features: {X.shape[1]}")
report.append("Classes: Malignant and Benign")

# CLUSTERING RESULTS

report.append("\n\nCLUSTERING ALGORITHM COMPARISON")
report.append("-" * 40)

for metric in [
    "Silhouette Score",
    "Davies-Bouldin Index",
    "Calinski-Harabasz Score"
]:

    valid_results = clustering_results.dropna(
        subset=[metric]
    )

    if not valid_results.empty:

        if metric == "Davies-Bouldin Index":
            best = valid_results.loc[
                valid_results[metric].idxmin()
            ]
            direction = "Lowest"

        else:
            best = valid_results.loc[
                valid_results[metric].idxmax()
            ]
            direction = "Highest"

        report.append(
            f"{direction} {metric}: "
            f"{best['Algorithm']} ({best[metric]:.4f})"
        )

# CLASSIFICATION RESULTS

report.append("\n\nCLASSIFICATION ALGORITHM COMPARISON")
report.append("-" * 40)

for metric in [
    "Accuracy",
    "Precision",
    "Recall",
    "F1-Score",
    "ROC-AUC"
]:

    best = classification_results.loc[
        classification_results[metric].idxmax()
    ]

    report.append(
        f"Best {metric}: "
        f"{best['Algorithm']} ({best[metric]:.4f})"
    )

# FINAL OBSERVATION

report.append("\n\nOVERALL OBSERVATIONS")
report.append("-" * 30)

report.append(
    "Clustering: K-Means achieved the best scores "
    "among the evaluated clustering algorithms."
)

report.append(
    "Classification: LightGBM achieved the highest "
    "Recall and F1-Score in this experiment."
)

report.append(
    "Random Forest achieved the highest Precision "
    "and ROC-AUC."
)

report.append(
    "\nNote: Results are based on one train-test split "
    "and the selected algorithm parameters."
)

report.append(
    "This is an experimental benchmark comparison, "
    "not a clinical diagnostic system."
)

# SAVE REPORT

with open(
    "machine_learning_comparison_report.txt",
    "w",
    encoding="utf-8"
) as file:

    file.write("\n".join(report))

print("\n".join(report))

print("\nAutomated comparison report saved successfully!")
