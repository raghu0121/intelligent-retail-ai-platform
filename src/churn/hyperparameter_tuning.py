
"""Chronological hyperparameter tuning for customer churn."""

from pathlib import Path
from itertools import product
from time import perf_counter
import json

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, FunctionTransformer
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier,
)

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    brier_score_loss,
)

from xgboost import XGBClassifier
from lightgbm import LGBMClassifier


# ==========================================================
# CONFIGURATION
# ==========================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data" / "processed"

REPORT_DIR = PROJECT_ROOT / "reports" / "churn"

RANDOM_STATE = 42

N_JOBS = 2

EXPECTED_TRAIN_ROWS = 2831

EXPECTED_VALIDATION_ROWS = 3349

EXPECTED_FEATURES = 20

EXPECTED_CONFIGURATIONS = 55


# ==========================================================
# DATASET DISCOVERY
# ==========================================================

def normalize_name(value):

    return "".join(
        character
        for character in str(value).lower()
        if character.isalnum()
    )


def identify_target(columns):

    aliases = {
        "churn",
        "churned",
        "ischurned",
        "churnlabel",
        "churntarget",
        "target",
        "label",
    }

    matches = [
        column
        for column in columns
        if normalize_name(column) in aliases
    ]

    if len(matches) != 1:

        raise ValueError(
            f"Unable to identify churn target: {matches}. "
            f"Available columns: {list(columns)}"
        )

    return matches[0]


def identify_metadata(columns):

    aliases = {
        "customerid",
        "customer",
        "snapshotdate",
        "cutoffdate",
        "observationdate",
        "predictiondate",
        "referencedate",
        "snapshot",
        "cutoff",
        "asofdate",
    }

    return [
        column
        for column in columns
        if normalize_name(column) in aliases
    ]


def discover_datasets():
    """Discover historical churn partitions without reading test files."""

    files = sorted(DATA_DIR.rglob("*.parquet"))

    selected = {}

    for path in files:

        relative = str(
            path.relative_to(DATA_DIR)
        ).lower()

        if "churn" not in relative:
            continue

        if "test" in relative:
            continue

        name = path.stem.lower()

        if "train" in name:

            partition = "train"

        elif "validation" in name or "val" in name:

            partition = "validation"

        else:
            continue

        if partition in selected:

            raise ValueError(
                f"Multiple churn {partition} datasets found."
            )

        selected[partition] = path

    if set(selected) != {"train", "validation"}:

        raise FileNotFoundError(
            "Could not uniquely identify the existing churn "
            "training and validation Parquet files. "
            f"Discovered paths: {selected}"
        )

    return selected


def load_datasets():

    paths = discover_datasets()

    train = pd.read_parquet(paths["train"])

    validation = pd.read_parquet(
        paths["validation"]
    )

    print("Training dataset:", paths["train"])

    print("Validation dataset:", paths["validation"])

    return train, validation


# ==========================================================
# FEATURE PREPARATION
# ==========================================================

def prepare_inputs(train, validation):

    target = identify_target(train.columns)

    metadata = identify_metadata(train.columns)

    features = [
        column
        for column in train.columns
        if column not in [target, *metadata]
    ]

    if len(features) != EXPECTED_FEATURES:

        raise ValueError(
            f"Expected 20 features, found {len(features)}. "
            f"Features: {features}"
        )

    if set(train.columns) != set(validation.columns):

        raise ValueError(
            "Training and validation schemas differ."
        )

    if len(train) != EXPECTED_TRAIN_ROWS:

        raise ValueError(
            f"Unexpected training rows: {len(train)}"
        )

    if len(validation) != EXPECTED_VALIDATION_ROWS:

        raise ValueError(
            f"Unexpected validation rows: {len(validation)}"
        )

    X_train = train[features].astype(np.float64)

    X_validation = validation[features].astype(
        np.float64
    )

    y_train = train[target].to_numpy()

    y_validation = validation[target].to_numpy()

    for name, X, y in [

        ("Training", X_train, y_train),

        ("Validation", X_validation, y_validation),
    ]:

        if not np.isfinite(X.to_numpy()).all():

            raise ValueError(
                f"{name} contains invalid feature values."
            )

        if set(np.unique(y)) != {0, 1}:

            raise ValueError(
                f"{name} target is not binary."
            )

    return (
        X_train,
        X_validation,
        y_train.astype(int),
        y_validation.astype(int),
        features,
    )


# ==========================================================
# LOGISTIC PREPROCESSING
# ==========================================================

def build_logistic_preprocessor(X_train):
    """Choose transformations using training data only."""

    log_features = []

    standard_features = []

    for column in X_train.columns:

        values = X_train[column]

        if (
            values.ge(0).all()
            and values.nunique() > 2
            and values.skew() > 1
        ):

            log_features.append(column)

        else:

            standard_features.append(column)

    transformers = []

    if log_features:

        log_pipeline = Pipeline([

            (
                "log",
                FunctionTransformer(
                    np.log1p,
                    feature_names_out="one-to-one",
                ),
            ),

            ("scale", StandardScaler()),
        ])

        transformers.append((

            "log_scaled",

            log_pipeline,

            log_features,
        ))

    if standard_features:

        transformers.append((

            "standard_scaled",

            StandardScaler(),

            standard_features,
        ))

    return ColumnTransformer(

        transformers=transformers,

        remainder="drop",
    )


# ==========================================================
# PARAMETER SEARCH SPACE
# ==========================================================

def get_search_space():

    configurations = []

    def add(family, parameters):

        configurations.append({

            "ModelFamily": family,

            "Parameters": parameters,
        })

    # Logistic Regression: 7 configurations

    for C in [
        0.001,
        0.01,
        0.1,
        1.0,
        10.0,
        100.0,
        1000.0,
    ]:

        add(
            "LogisticRegression",
            {"C": C},
        )

    # Random Forest: 12 configurations

    for depth, leaf in product(

        [4, 6, 8, 12],

        [5, 10, 20],
    ):

        add("RandomForest", {

            "n_estimators": 300,

            "max_depth": depth,

            "min_samples_leaf": leaf,
        })

    # Gradient Boosting: 12 configurations

    for depth, rate, estimators in product(

        [1, 2, 3],

        [0.03, 0.1],

        [100, 200],
    ):

        add("GradientBoosting", {

            "max_depth": depth,

            "learning_rate": rate,

            "n_estimators": estimators,
        })

    # XGBoost: 12 configurations

    for depth, rate, regularization in product(

        [2, 3, 4],

        [0.03, 0.1],

        [1.0, 10.0],
    ):

        add("XGBoost", {

            "max_depth": depth,

            "learning_rate": rate,

            "reg_lambda": regularization,

            "n_estimators": 200,
        })

    # LightGBM: 12 configurations

    for leaves, rate, child_samples in product(

        [7, 15, 31],

        [0.03, 0.1],

        [20, 50],
    ):

        depth = {
            7: 3,
            15: 4,
            31: 5,
        }[leaves]

        add("LightGBM", {

            "num_leaves": leaves,

            "max_depth": depth,

            "learning_rate": rate,

            "min_child_samples": child_samples,

            "n_estimators": 200,
        })

    if len(configurations) != EXPECTED_CONFIGURATIONS:

        raise AssertionError(
            "Unexpected search-space size."
        )

    return configurations


# ==========================================================
# MODEL FACTORY
# ==========================================================

def build_model(
    family,
    parameters,
    X_train,
    class_weight=None,
):

    parameters = dict(parameters)

    if family == "LogisticRegression":

        estimator = LogisticRegression(

            solver="lbfgs",

            max_iter=3000,

            random_state=RANDOM_STATE,

            class_weight=class_weight,

            **parameters,
        )

        return Pipeline([

            (
                "preprocessor",
                build_logistic_preprocessor(X_train),
            ),

            ("classifier", estimator),
        ])

    if family == "RandomForest":

        return RandomForestClassifier(

            random_state=RANDOM_STATE,

            n_jobs=N_JOBS,

            class_weight=class_weight,

            **parameters,
        )

    if family == "GradientBoosting":

        return GradientBoostingClassifier(

            random_state=RANDOM_STATE,

            **parameters,
        )

    if family == "XGBoost":

        return XGBClassifier(

            objective="binary:logistic",

            eval_metric="logloss",

            tree_method="hist",

            random_state=RANDOM_STATE,

            n_jobs=N_JOBS,

            subsample=0.8,

            colsample_bytree=0.8,

            verbosity=0,

            **parameters,
        )

    if family == "LightGBM":

        return LGBMClassifier(

            objective="binary",

            random_state=RANDOM_STATE,

            n_jobs=N_JOBS,

            class_weight=class_weight,

            deterministic=True,

            force_col_wise=True,

            verbosity=-1,

            **parameters,
        )

    raise ValueError(
        f"Unsupported classifier: {family}"
    )


# ==========================================================
# EVALUATION
# ==========================================================

def evaluate_probabilities(
    actual,
    probabilities,
    threshold=0.5,
):

    probabilities = np.asarray(
        probabilities,
        dtype=np.float64,
    )

    if probabilities.ndim != 1:

        raise ValueError(
            "Probabilities must be one-dimensional."
        )

    if len(actual) != len(probabilities):

        raise ValueError(
            "Prediction length mismatch."
        )

    if not np.isfinite(probabilities).all():

        raise ValueError(
            "Nonfinite probabilities."
        )

    if (
        (probabilities < 0)
        | (probabilities > 1)
    ).any():

        raise ValueError(
            "Invalid probability range."
        )

    predicted = (
        probabilities >= threshold
    ).astype(int)

    return {

        "ROC_AUC": roc_auc_score(
            actual,
            probabilities,
        ),

        "AveragePrecision": average_precision_score(
            actual,
            probabilities,
        ),

        "Accuracy": accuracy_score(
            actual,
            predicted,
        ),

        "BalancedAccuracy": balanced_accuracy_score(
            actual,
            predicted,
        ),

        "Precision": precision_score(
            actual,
            predicted,
            zero_division=0,
        ),

        "Recall": recall_score(
            actual,
            predicted,
            zero_division=0,
        ),

        "F1": f1_score(
            actual,
            predicted,
            zero_division=0,
        ),

        "BrierScore": brier_score_loss(
            actual,
            probabilities,
        ),
    }


# ==========================================================
# HYPERPARAMETER TUNING
# ==========================================================

def run_search(
    X_train,
    X_validation,
    y_train,
    y_validation,
):

    configurations = get_search_space()

    records = []

    total = len(configurations)

    for index, configuration in enumerate(
        configurations,
        start=1,
    ):

        family = configuration["ModelFamily"]

        parameters = configuration["Parameters"]

        candidate_id = f"Candidate_{index:03d}"

        started = perf_counter()

        model = build_model(

            family,

            parameters,

            X_train,
        )

        model.fit(
            X_train,
            y_train,
        )

        train_probability = model.predict_proba(
            X_train
        )[:, 1]

        validation_probability = model.predict_proba(
            X_validation
        )[:, 1]

        train_metrics = evaluate_probabilities(

            y_train,

            train_probability,
        )

        validation_metrics = evaluate_probabilities(

            y_validation,

            validation_probability,
        )

        duration = perf_counter() - started

        record = {

            "CandidateID": candidate_id,

            "ModelFamily": family,

            "Parameters": json.dumps(
                parameters,
                sort_keys=True,
            ),

            "TrainingRows": len(y_train),

            "ValidationRows": len(y_validation),

            "Features": X_train.shape[1],

            "Threshold": 0.5,

            "TrainingSeconds": duration,
        }

        record.update({

            f"Train_{metric}": value

            for metric, value in train_metrics.items()
        })

        record.update({

            f"Validation_{metric}": value

            for metric, value in validation_metrics.items()
        })

        record["ROC_AUC_Gap"] = (

            train_metrics["ROC_AUC"]

            - validation_metrics["ROC_AUC"]
        )

        records.append(record)

        print(

            f"[{index:02d}/{total}] "

            f"{family:<20} "

            f"ROC-AUC={validation_metrics['ROC_AUC']:.6f} "

            f"AP={validation_metrics['AveragePrecision']:.6f} "

            f"Time={duration:.2f}s",

            flush=True,
        )

    return pd.DataFrame(records)


# ==========================================================
# RANKING
# ==========================================================

def rank_candidates(results):

    ranking = results.sort_values(

        [

            "Validation_ROC_AUC",

            "Validation_AveragePrecision",

            "Validation_BrierScore",

            "CandidateID",
        ],

        ascending=[
            False,
            False,
            True,
            True,
        ],

    ).reset_index(drop=True)

    ranking["PrimaryRank"] = np.arange(

        1,

        len(ranking) + 1,
    )

    ranking["FamilyRank"] = (

        ranking.groupby("ModelFamily")

        .cumcount()

        + 1
    )

    return ranking


def select_family_leaders(ranking):

    return ranking.loc[

        ranking["FamilyRank"].eq(1)

    ].reset_index(drop=True)


def compare_original_models(leaders):

    original_path = (

        REPORT_DIR

        / "consolidated_churn_model_ranking.csv"
    )

    original = pd.read_csv(original_path)

    original = original[[

        "ModelFamily",

        "ROC_AUC",

        "AveragePrecision",

        "BrierScore",
    ]].rename(columns={

        "ROC_AUC": "Original_ROC_AUC",

        "AveragePrecision": "Original_AveragePrecision",

        "BrierScore": "Original_BrierScore",
    })

    comparison = leaders.merge(

        original,

        on="ModelFamily",

        how="left",

        validate="one_to_one",
    )

    if comparison[
        "Original_ROC_AUC"
    ].isna().any():

        raise ValueError(
            "Missing original model metrics."
        )

    comparison["ROC_AUC_Change"] = (

        comparison["Validation_ROC_AUC"]

        - comparison["Original_ROC_AUC"]
    )

    comparison["AveragePrecision_Change"] = (

        comparison["Validation_AveragePrecision"]

        - comparison["Original_AveragePrecision"]
    )

    comparison["BrierScore_Reduction"] = (

        comparison["Original_BrierScore"]

        - comparison["Validation_BrierScore"]
    )

    comparison["ImprovedROC_AUC"] = (

        comparison["ROC_AUC_Change"] > 0
    )

    return comparison


# ==========================================================
# VALIDATION
# ==========================================================

def validate_search(
    results,
    ranking,
    leaders,
    comparison,
):

    expected_counts = {

        "LogisticRegression": 7,

        "RandomForest": 12,

        "GradientBoosting": 12,

        "XGBoost": 12,

        "LightGBM": 12,
    }

    checks = {

        "55 candidate configurations":
            len(results) == 55,

        "Unique candidate identifiers":
            results["CandidateID"].is_unique,

        "Expected model families":
            set(results["ModelFamily"])
            == set(expected_counts),

        "Expected family search sizes":
            results["ModelFamily"]
            .value_counts()
            .to_dict() == expected_counts,

        "Correct training population":
            results["TrainingRows"]
            .eq(EXPECTED_TRAIN_ROWS).all(),

        "Correct validation population":
            results["ValidationRows"]
            .eq(EXPECTED_VALIDATION_ROWS).all(),

        "Correct feature count":
            results["Features"]
            .eq(EXPECTED_FEATURES).all(),

        "Fixed evaluation threshold":
            results["Threshold"].eq(0.5).all(),

        "Positive execution times":
            results["TrainingSeconds"].gt(0).all(),

        "Complete ranking":
            len(ranking) == 55,

        "Consecutive primary ranks":
            ranking["PrimaryRank"].tolist()
            == list(range(1, 56)),

        "ROC-AUC sorted descending":
            ranking["Validation_ROC_AUC"]
            .is_monotonic_decreasing,

        "Five family leaders":
            len(leaders) == 5,

        "Unique family leaders":
            leaders["ModelFamily"].is_unique,

        "Correct family leader ranks":
            leaders["FamilyRank"].eq(1).all(),

        "Five original comparisons":
            len(comparison) == 5,

        "Original metrics available":
            comparison["Original_ROC_AUC"]
            .notna().all(),

        "Correct ROC-AUC differences":
            np.allclose(

                comparison["ROC_AUC_Change"],

                comparison["Validation_ROC_AUC"]

                - comparison["Original_ROC_AUC"],
            ),
    }

    metrics = [

        "ROC_AUC",

        "AveragePrecision",

        "Accuracy",

        "BalancedAccuracy",

        "Precision",

        "Recall",

        "F1",

        "BrierScore",
    ]

    for partition in ["Train", "Validation"]:

        for metric in metrics:

            column = f"{partition}_{metric}"

            checks[f"{column}: finite"] = (

                np.isfinite(results[column]).all()
            )

            checks[f"{column}: valid range"] = (

                results[column].between(0, 1).all()
            )

    for family in expected_counts:

        best = results.loc[

            results["ModelFamily"].eq(family),

            "Validation_ROC_AUC",

        ].max()

        selected = leaders.loc[

            leaders["ModelFamily"].eq(family),

            "Validation_ROC_AUC",

        ].iloc[0]

        checks[f"{family}: correct leader"] = (

            np.isclose(best, selected)
        )

    records = []

    for name, passed in checks.items():

        status = (
            "PASSED" if passed else "FAILED"
        )

        print(f"{status} | {name}")

        records.append({

            "Check": name,

            "Status": status,
        })

        if not passed:

            raise AssertionError(name)

    return pd.DataFrame(records)


# ==========================================================
# MAIN EXECUTION
# ==========================================================

def main():

    started = perf_counter()

    print("=" * 70)

    print("CUSTOMER CHURN HYPERPARAMETER TUNING")

    print("=" * 70)

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    train, validation = load_datasets()

    (

        X_train,

        X_validation,

        y_train,

        y_validation,

        features,

    ) = prepare_inputs(
        train,
        validation,
    )

    print("Training shape:", X_train.shape)

    print("Validation shape:", X_validation.shape)

    print("Features:", features)

    print(
        "Training churn prevalence:",
        y_train.mean(),
    )

    print(
        "Validation churn prevalence:",
        y_validation.mean(),
    )

    results = run_search(

        X_train,

        X_validation,

        y_train,

        y_validation,
    )

    ranking = rank_candidates(results)

    leaders = select_family_leaders(ranking)

    comparison = compare_original_models(leaders)

    checks = validate_search(

        results,

        ranking,

        leaders,

        comparison,
    )

    reports = {

        "churn_tuning_all_candidates.csv":
            results,

        "churn_tuning_validation_ranking.csv":
            ranking,

        "churn_tuning_family_leaders.csv":
            leaders,

        "churn_tuning_original_comparison.csv":
            comparison,

        "churn_tuning_validation.csv":
            checks,
    }

    for filename, report in reports.items():

        report.to_csv(

            REPORT_DIR / filename,

            index=False,
        )

    print("\nTOP TEN CONFIGURATIONS")

    columns = [

        "PrimaryRank",

        "CandidateID",

        "ModelFamily",

        "Validation_ROC_AUC",

        "Validation_AveragePrecision",

        "Validation_BrierScore",

        "ROC_AUC_Gap",
    ]

    print(

        ranking[columns]

        .head(10)

        .round(6)

        .to_string(index=False)
    )

    print("\nFAMILY LEADERS")

    print(

        leaders[columns]

        .round(6)

        .to_string(index=False)
    )

    print("\nCOMPARISON WITH ORIGINAL MODELS")

    print(

        comparison[[

            "ModelFamily",

            "Original_ROC_AUC",

            "Validation_ROC_AUC",

            "ROC_AUC_Change",

            "ImprovedROC_AUC",

        ]]

        .round(6)

        .to_string(index=False)
    )

    print("\n" + "=" * 70)

    print(
        "Candidate configurations:",
        len(results),
    )

    print(
        "Classifier families:",
        len(leaders),
    )

    print(
        "Validation checks passed:",
        len(checks),
    )

    print(
        "CSV reports generated:",
        len(reports),
    )

    print(
        "Test dataset accessed: NO"
    )

    print(
        "Final model selected: NO"
    )

    print(
        f"Total execution time: "
        f"{perf_counter() - started:.2f} seconds"
    )

    print("HYPERPARAMETER TUNING COMPLETED")

    print("=" * 70)


if __name__ == "__main__":
    main()
