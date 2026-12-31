"""Train and benchmark 5-Fold CV classifiers for Remote Work Burnout_Level prediction."""

import json
import os
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC

warnings.filterwarnings("ignore")

DATA_PATH = "/content/remotework/data/post_pandemic_remote_work_health_impact_2025.csv"
MODEL_OUT = "/content/remotework/models/burnout_model.joblib"
BENCH_OUT = "/content/remotework/models/model_benchmark.json"
RANDOM_STATE = 42
TARGET = "Burnout_Level"
CLASS_ORDER = ["Low", "Medium", "High"]

PHYSICAL_ISSUES = [
    "Eye Strain",
    "Back Pain",
    "Shoulder Pain",
    "Neck Pain",
    "Wrist Pain",
]


def prepare_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    raw_rows = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    # Fill true absence labels for nullable survey fields
    df["Mental_Health_Status"] = df["Mental_Health_Status"].fillna("None").astype(str)
    df["Physical_Health_Issues"] = df["Physical_Health_Issues"].fillna("None").astype(str)
    df["Physical_Issue_Count"] = df["Physical_Health_Issues"].apply(
        lambda x: 0 if x == "None" else len([i for i in x.split("; ") if i.strip()])
    )
    df["Has_Mental_Health_Condition"] = (df["Mental_Health_Status"] != "None").astype(int)
    for issue in PHYSICAL_ISSUES:
        col = f"Issue_{issue.replace(' ', '_')}"
        df[col] = df["Physical_Health_Issues"].apply(lambda x, iss=issue: int(iss in x))
    df.attrs["raw_rows"] = raw_rows
    df.attrs["dedup_rows"] = len(df)
    df.attrs["duplicates_removed"] = raw_rows - len(df)
    return df


def main():
    raw_df = pd.read_csv(DATA_PATH)
    raw_rows = int(len(raw_df))
    raw_cols = int(raw_df.shape[1])
    raw_missing = {k: int(v) for k, v in raw_df.isnull().sum().items() if v > 0}
    duplicates_found = int(raw_df.duplicated().sum())

    df = prepare_dataframe(raw_df)

    num_features = [
        "Age",
        "Hours_Per_Week",
        "Work_Life_Balance_Score",
        "Social_Isolation_Score",
        "Physical_Issue_Count",
    ]
    cat_features = [
        "Gender",
        "Region",
        "Industry",
        "Job_Role",
        "Work_Arrangement",
        "Mental_Health_Status",
        "Salary_Range",
    ]
    features = num_features + cat_features

    # Ensure zero target/post-event columns leaked into features
    forbidden_cols = {TARGET, "Survey_Date", "Physical_Health_Issues"}
    leaked_cols = sorted(list(set(features) & forbidden_cols))

    X = df[features].copy()
    y = df[TARGET].astype(str).copy()

    # Check exact row overlap between train and test BEFORE fitting
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )
    train_hashes = set(pd.util.hash_pandas_object(X_train, index=False).tolist())
    test_hashes = pd.util.hash_pandas_object(X_test, index=False).tolist()
    overlap_count = int(sum(1 for h in test_hashes if h in train_hashes))

    def make_preprocessor():
        return ColumnTransformer(
            transformers=[
                ("num", StandardScaler(), num_features),
                (
                    "cat",
                    OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                    cat_features,
                ),
            ],
            remainder="drop",
        )

    candidates = {
        "Logistic Regression": LogisticRegression(
            max_iter=1000, C=1.0, random_state=RANDOM_STATE
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=8,
            min_samples_leaf=5,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "Extra Trees": ExtraTreesClassifier(
            n_estimators=200,
            max_depth=10,
            min_samples_leaf=5,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=120,
            max_depth=3,
            learning_rate=0.05,
            subsample=0.9,
            random_state=RANDOM_STATE,
        ),
        "SVC (RBF)": SVC(
            C=1.0,
            kernel="rbf",
            probability=True,
            random_state=RANDOM_STATE,
        ),
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    scoring = {
        "accuracy": "accuracy",
        "f1_macro": "f1_macro",
        "f1_weighted": "f1_weighted",
        "roc_auc_ovr": "roc_auc_ovr",
    }

    results = []
    fitted_pipelines = {}

    for name, est in candidates.items():
        pipe = Pipeline(steps=[("prep", make_preprocessor()), ("model", est)])
        cv_res = cross_validate(
            pipe, X_train, y_train, cv=cv, scoring=scoring, n_jobs=-1
        )
        pipe.fit(X_train, y_train)
        fitted_pipelines[name] = pipe

        y_pred = pipe.predict(X_test)
        y_proba = pipe.predict_proba(X_test)
        classes = list(pipe.classes_)

        test_acc = float(accuracy_score(y_test, y_pred))
        test_f1_macro = float(f1_score(y_test, y_pred, average="macro"))
        test_f1_weighted = float(f1_score(y_test, y_pred, average="weighted"))
        test_roc_auc = float(
            roc_auc_score(
                y_test,
                y_proba,
                multi_class="ovr",
                labels=classes,
            )
        )

        row = {
            "model": name,
            "cv_accuracy_mean": round(float(np.mean(cv_res["test_accuracy"])), 4),
            "cv_accuracy_std": round(float(np.std(cv_res["test_accuracy"])), 4),
            "cv_f1_macro_mean": round(float(np.mean(cv_res["test_f1_macro"])), 4),
            "cv_f1_macro_std": round(float(np.std(cv_res["test_f1_macro"])), 4),
            "cv_f1_weighted_mean": round(float(np.mean(cv_res["test_f1_weighted"])), 4),
            "cv_f1_weighted_std": round(float(np.std(cv_res["test_f1_weighted"])), 4),
            "cv_roc_auc_mean": round(float(np.mean(cv_res["test_roc_auc_ovr"])), 4),
            "cv_roc_auc_std": round(float(np.std(cv_res["test_roc_auc_ovr"])), 4),
            "test_accuracy": round(test_acc, 4),
            "test_f1_macro": round(test_f1_macro, 4),
            "test_f1_weighted": round(test_f1_weighted, 4),
            "test_roc_auc_ovr": round(test_roc_auc, 4),
        }
        results.append(row)
        print(
            f"{name:22s} | CV Acc: {row['cv_accuracy_mean']*100:.2f}%±{row['cv_accuracy_std']*100:.2f}% "
            f"| CV F1w: {row['cv_f1_weighted_mean']*100:.2f}% | CV AUC: {row['cv_roc_auc_mean']*100:.2f}% "
            f"| Test Acc: {test_acc*100:.2f}% | Test F1w: {test_f1_weighted*100:.2f}% | Test AUC: {test_roc_auc*100:.2f}%"
        )

    # Select best model by 5-Fold CV ROC-AUC OvR (threshold-independent ranking) then CV Accuracy
    results_sorted = sorted(
        results,
        key=lambda r: (r["cv_roc_auc_mean"], r["cv_f1_weighted_mean"]),
        reverse=True,
    )
    best_name = results_sorted[0]["model"]
    best_pipe = fitted_pipelines[best_name]

    y_pred_best = best_pipe.predict(X_test)
    cm = confusion_matrix(y_test, y_pred_best, labels=CLASS_ORDER).tolist()
    report = classification_report(
        y_test, y_pred_best, labels=CLASS_ORDER, output_dict=True, zero_division=0
    )

    # Feature importance / coefficient magnitude aggregated back to original features
    prep = best_pipe.named_steps["prep"]
    est = best_pipe.named_steps["model"]
    ohe = prep.named_transformers_["cat"]
    encoded_cat_names = list(ohe.get_feature_names_out(cat_features))
    all_encoded_names = num_features + encoded_cat_names

    if hasattr(est, "feature_importances_"):
        raw_imp = np.asarray(est.feature_importances_, dtype=float)
    elif hasattr(est, "coef_"):
        raw_imp = np.mean(np.abs(np.asarray(est.coef_, dtype=float)), axis=0)
    else:
        raw_imp = np.zeros(len(all_encoded_names), dtype=float)

    grouped_imp = {f: 0.0 for f in features}
    for col_name, val in zip(all_encoded_names, raw_imp):
        if col_name in num_features:
            grouped_imp[col_name] += float(val)
        else:
            for cf in cat_features:
                if col_name.startswith(f"{cf}_"):
                    grouped_imp[cf] += float(val)
                    break

    total_imp = sum(grouped_imp.values()) or 1.0
    feature_importance = sorted(
        [
            {"feature": k, "importance": round(v / total_imp, 4)}
            for k, v in grouped_imp.items()
        ],
        key=lambda x: x["importance"],
        reverse=True,
    )

    # Save best model artifact
    os.makedirs(os.path.dirname(MODEL_OUT), exist_ok=True)
    joblib.dump(best_pipe, MODEL_OUT, compress=3)
    model_size_kb = round(os.path.getsize(MODEL_OUT) / 1024.0, 2)

    # Build payload for dashboard transparency
    payload = {
        "dataset": {
            "source": "pratyushpuri/remote-work-health-impact-survey-2025",
            "filename": "post_pandemic_remote_work_health_impact_2025.csv",
            "raw_rows": raw_rows,
            "raw_cols": raw_cols,
            "clean_rows": int(len(df)),
            "duplicates_removed": duplicates_found,
            "raw_missing": raw_missing,
            "target": TARGET,
            "class_order": CLASS_ORDER,
            "class_distribution": {
                k: int((df[TARGET] == k).sum()) for k in CLASS_ORDER
            },
            "date_min": str(raw_df["Survey_Date"].min()),
            "date_max": str(raw_df["Survey_Date"].max()),
        },
        "features": {
            "numeric": num_features,
            "categorical": cat_features,
            "all": features,
        },
        "leakage_audit": {
            "dedup_before_split": True,
            "raw_to_clean": f"{raw_rows:,} -> {len(df):,}",
            "duplicates_removed": duplicates_found,
            "train_size": int(len(X_train)),
            "test_size": int(len(X_test)),
            "train_test_overlap": overlap_count,
            "leaked_columns": leaked_cols,
            "pipeline_isolated": True,
            "random_state": RANDOM_STATE,
        },
        "selected_model": best_name,
        "selected_metrics": results_sorted[0],
        "model_file": "models/burnout_model.joblib",
        "model_size_kb": model_size_kb,
        "benchmark": results_sorted,
        "confusion_matrix": {
            "labels": CLASS_ORDER,
            "matrix": cm,
        },
        "classification_report": {
            k: {
                "precision": round(float(v["precision"]), 4),
                "recall": round(float(v["recall"]), 4),
                "f1_score": round(float(v["f1-score"]), 4),
                "support": int(v["support"]),
            }
            for k, v in report.items()
            if k in CLASS_ORDER
        },
        "feature_importance": feature_importance,
    }

    with open(BENCH_OUT, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print("\n=== BEST MODEL SELECTED ===")
    print(f"Model: {best_name} | File: {MODEL_OUT} ({model_size_kb} KB)")
    print(f"Leakage audit: overlap={overlap_count}, leaked_cols={leaked_cols}")
    print("Top 5 Features:")
    for item in feature_importance[:5]:
        print(f"  {item['feature']}: {item['importance']*100:.2f}%")


if __name__ == "__main__":
    main()
