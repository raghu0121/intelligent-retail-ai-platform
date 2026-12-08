
"""Consolidated evaluation of retail demand forecasting baselines."""

import gc
from pathlib import Path
from time import perf_counter

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from PIL import Image

from src.demand.demand_features import (
    FEATURE_CONFIG,
    TARGET_COLUMN,
)

from src.demand.dataset_builder import (
    get_dataset_path,
)

from src.demand.temporal_split import (
    VALIDATION_START,
    TEST_START,
)

from src.forecasting.forecast_metrics import (
    calculate_training_scales,
    evaluate_forecast,
)

from src.forecasting.naive_forecast import (
    predict_naive,
)

from src.forecasting.seasonal_naive_forecast import (
    predict_seasonal_naive,
)

from src.forecasting.moving_average_forecast import (
    MOVING_AVERAGE_WINDOWS,
    predict_moving_average,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]

REPORT_DIR = PROJECT_ROOT / "reports" / "forecasting"

FIGURE_DIR = REPORT_DIR / "figures"

FREQUENCY_NAMES = {
    "D": "Daily",
    "W-MON": "Weekly",
}

PARTITIONS = [
    "train",
    "validation",
]

PRIMARY_METRIC = "MAE"


def get_model_names(frequency):
    """Return supported baseline configurations."""

    if frequency not in FREQUENCY_NAMES:

        raise ValueError(
            f"Unsupported frequency: {frequency}"
        )

    models = ["Naive"]

    if frequency == "D":

        models.append("SeasonalNaive")

    models.extend([
        f"MovingAverage_{window}"
        for window in MOVING_AVERAGE_WINDOWS[frequency]
    ])

    return models


def get_required_columns(frequency):
    """Return only columns required for baseline comparison."""

    date_column = FEATURE_CONFIG[frequency]["DateColumn"]

    columns = [
        "StockCode",
        date_column,
        TARGET_COLUMN,
        "Lag_1",
    ]

    if frequency == "D":

        columns.append("Lag_7")

    columns.extend([
        f"RollingMean_{window}"
        for window in MOVING_AVERAGE_WINDOWS[frequency]
    ])

    return columns


def load_comparison_partition(frequency, partition):
    """Load training or validation data without accessing test data."""

    if partition not in PARTITIONS:

        raise ValueError(
            "Only training and validation are permitted"
        )

    data = pd.read_parquet(
        get_dataset_path(frequency, partition),
        columns=get_required_columns(frequency),
        engine="pyarrow",
    )

    date_column = FEATURE_CONFIG[frequency]["DateColumn"]

    if data.empty:

        raise ValueError(
            "Forecasting partition is empty"
        )

    if data.isna().any().any():

        raise ValueError(
            "Forecasting partition contains missing values"
        )

    if data.duplicated(
        ["StockCode", date_column]
    ).any():

        raise ValueError(
            "Duplicate forecasting observation keys"
        )

    if partition == "train":

        correct_dates = data[date_column].lt(
            VALIDATION_START
        )

    else:

        correct_dates = (
            data[date_column].ge(VALIDATION_START)
            & data[date_column].lt(TEST_START)
        )

    if not correct_dates.all():

        raise ValueError(
            "Incorrect chronological partition boundaries"
        )

    return data


def generate_predictions(data, frequency, model):
    """Dispatch predictions to existing baseline functions."""

    if model not in get_model_names(frequency):

        raise ValueError(
            f"Unsupported model: {model}"
        )

    if model == "Naive":

        return predict_naive(data)

    if model == "SeasonalNaive":

        return predict_seasonal_naive(data)

    window = int(model.rsplit("_", 1)[1])

    return predict_moving_average(
        data,
        frequency,
        window,
    )


def calculate_product_metrics(
    data,
    predicted,
    training_scales,
    frequency,
    model,
):
    """Calculate validation performance for each product."""

    actual = data[TARGET_COLUMN].to_numpy(
        dtype=np.float64
    )

    errors = predicted - actual

    diagnostics = pd.DataFrame({
        "StockCode": data["StockCode"].to_numpy(),
        "Actual": actual,
        "Predicted": predicted,
        "Error": errors,
        "AbsoluteError": np.abs(errors),
        "SquaredError": errors ** 2,
    })

    products = (
        diagnostics.groupby("StockCode")
        .agg(
            Observations=("Actual", "size"),
            ActualQuantity=("Actual", "sum"),
            PredictedQuantity=("Predicted", "sum"),
            MAE=("AbsoluteError", "mean"),
            MSE=("SquaredError", "mean"),
            Bias=("Error", "mean"),
            TotalAbsoluteError=("AbsoluteError", "sum"),
        )
        .reset_index()
    )

    products["RMSE"] = np.sqrt(
        products.pop("MSE")
    )

    denominator = products["ActualQuantity"].replace(
        0,
        np.nan,
    )

    products["WAPE"] = (
        products["TotalAbsoluteError"]
        / denominator
        * 100
    )

    products["BiasPct"] = (
        (
            products["PredictedQuantity"]
            - products["ActualQuantity"]
        )
        / denominator
        * 100
    )

    scale_map = training_scales.set_index(
        "StockCode"
    )["Scale"]

    scales = products["StockCode"].map(
        scale_map
    )

    valid_scales = scales.where(
        np.isfinite(scales) & scales.gt(0)
    )

    products["MASE"] = (
        products["MAE"] / valid_scales
    )

    products.insert(0, "Model", model)

    products.insert(0, "Frequency", frequency)

    return products


def calculate_period_totals(
    data,
    predicted,
    frequency,
    model,
):
    """Aggregate product predictions into total period demand."""

    date_column = FEATURE_CONFIG[frequency]["DateColumn"]

    periods = pd.DataFrame({
        "Period": data[date_column].to_numpy(),
        "ActualQuantity": data[TARGET_COLUMN].to_numpy(),
        "PredictedQuantity": predicted,
    })

    periods = (
        periods.groupby("Period", as_index=False)
        .agg(
            ActualQuantity=("ActualQuantity", "sum"),
            PredictedQuantity=("PredictedQuantity", "sum"),
        )
        .sort_values("Period")
    )

    periods["Error"] = (
        periods["PredictedQuantity"]
        - periods["ActualQuantity"]
    )

    periods["AbsoluteError"] = (
        periods["Error"].abs()
    )

    periods.insert(0, "Model", model)

    periods.insert(0, "Frequency", frequency)

    return periods


def evaluate_frequency(frequency):
    """Evaluate every baseline on identical chronological partitions."""

    print(f"\nFREQUENCY: {frequency}")
    print("=" * 70)

    metrics = []

    product_reports = []

    period_reports = []

    train = load_comparison_partition(
        frequency,
        "train",
    )

    training_scales = calculate_training_scales(
        train,
        frequency,
    )

    training_codes = set(train["StockCode"])

    for partition in PARTITIONS:

        if partition == "train":

            data = train

        else:

            data = load_comparison_partition(
                frequency,
                partition,
            )

        if not set(data["StockCode"]).issubset(
            training_codes
        ):

            raise ValueError(
                "Unexpected product outside training cohort"
            )

        print(
            f"\n{partition.upper()} observations: "
            f"{len(data):,}"
        )

        for model in get_model_names(frequency):

            start_time = perf_counter()

            predicted = generate_predictions(
                data,
                frequency,
                model,
            )

            prediction_seconds = (
                perf_counter() - start_time
            )

            result = evaluate_forecast(
                actual=data[TARGET_COLUMN],
                predicted=predicted,
                stock_codes=data["StockCode"],
                training_scales=training_scales,
            )

            metrics.append({
                "Frequency": frequency,
                "Dataset": partition.capitalize(),
                "Model": model,
                "Products": data["StockCode"].nunique(),
                "PredictionSeconds": prediction_seconds,
                **result,
            })

            if partition == "validation":

                product_reports.append(
                    calculate_product_metrics(
                        data,
                        predicted,
                        training_scales,
                        frequency,
                        model,
                    )
                )

                period_reports.append(
                    calculate_period_totals(
                        data,
                        predicted,
                        frequency,
                        model,
                    )
                )

            print(
                f"{model:20s} | "
                f"MAE: {result['MAE']:.4f} | "
                f"WAPE: {result['WAPE']:.4f}%"
            )

            del predicted

        del data

        if partition == "train":

            del train

        gc.collect()

    return (
        pd.DataFrame(metrics),
        pd.concat(product_reports, ignore_index=True),
        pd.concat(period_reports, ignore_index=True),
    )


def rank_validation_models(metrics):
    """Rank models separately for each forecasting frequency."""

    validation = metrics.loc[
        metrics["Dataset"].eq("Validation")
    ].copy()

    validation["AbsoluteBias"] = (
        validation["Bias"].abs()
    )

    ranking_metrics = [
        "MAE",
        "RMSE",
        "WAPE",
        "MASE",
        "AbsoluteBias",
    ]

    for metric in ranking_metrics:

        validation[f"{metric}Rank"] = (
            validation.groupby("Frequency")[metric]
            .rank(method="min", ascending=True)
        )

    naive = (
        validation.loc[
            validation["Model"].eq("Naive")
        ]
        .set_index("Frequency")
    )

    for metric in ["MAE", "RMSE", "WAPE"]:

        benchmark = validation["Frequency"].map(
            naive[metric]
        )

        validation[f"{metric}ImprovementPct"] = (
            (benchmark - validation[metric])
            / benchmark.replace(0, np.nan)
            * 100
        )

    validation = (
        validation.sort_values([
            "Frequency",
            PRIMARY_METRIC,
            "RMSE",
            "Model",
        ])
        .reset_index(drop=True)
    )

    validation["PrimaryRank"] = (
        validation.groupby("Frequency").cumcount() + 1
    )

    return validation


def summarize_product_comparison(products):
    """Compare each model against naive forecasting by product."""

    naive = products.loc[
        products["Model"].eq("Naive"),
        ["Frequency", "StockCode", "MAE"],
    ].rename(
        columns={"MAE": "NaiveMAE"}
    )

    compared = products.merge(
        naive,
        on=["Frequency", "StockCode"],
        how="left",
        validate="many_to_one",
    )

    if compared["NaiveMAE"].isna().any():

        raise AssertionError(
            "Missing product-level naive benchmark"
        )

    difference = (
        compared["NaiveMAE"] - compared["MAE"]
    )

    tied = np.isclose(
        difference,
        0,
        atol=1e-8,
        rtol=0,
    )

    compared["BetterThanNaive"] = (
        difference.gt(0) & ~tied
    )

    compared["EqualToNaive"] = tied

    compared["WorseThanNaive"] = (
        difference.lt(0) & ~tied
    )

    summary = (
        compared.groupby(["Frequency", "Model"])
        .agg(
            Products=("StockCode", "size"),
            BetterProducts=("BetterThanNaive", "sum"),
            EqualProducts=("EqualToNaive", "sum"),
            WorseProducts=("WorseThanNaive", "sum"),
            MedianProductMAE=("MAE", "median"),
            MeanProductMAE=("MAE", "mean"),
        )
        .reset_index()
    )

    summary["BetterProductsPct"] = (
        summary["BetterProducts"]
        / summary["Products"]
        * 100
    )

    return compared, summary


def evaluate_aggregate_demand(periods):
    """Evaluate forecasts after summing demand across products."""

    records = []

    for (frequency, model), group in periods.groupby(
        ["Frequency", "Model"]
    ):

        result = evaluate_forecast(
            group["ActualQuantity"],
            group["PredictedQuantity"],
        )

        records.append({
            "Frequency": frequency,
            "Model": model,
            **result,
        })

    return pd.DataFrame(records)


def validate_comparison(
    metrics,
    ranking,
    products,
    product_summary,
    periods,
    aggregate,
):
    """Validate consolidated results and benchmark fairness."""

    expected_models = {
        (frequency, model)
        for frequency in FREQUENCY_NAMES
        for model in get_model_names(frequency)
    }

    observed_models = set(
        ranking[["Frequency", "Model"]]
        .itertuples(index=False, name=None)
    )

    metric_columns = [
        "MAE",
        "RMSE",
        "WAPE",
        "Bias",
        "BiasPct",
    ]

    checks = {
        "Expected 18 evaluation results":
            len(metrics) == 18,

        "Expected nine validation results":
            len(ranking) == 9,

        "All baseline configurations present":
            observed_models == expected_models,

        "Only train and validation evaluated":
            set(metrics["Dataset"])
            == {"Train", "Validation"},

        "Unique model evaluation keys":
            not metrics.duplicated(
                ["Frequency", "Dataset", "Model"]
            ).any(),

        "Core metrics finite":
            np.isfinite(
                metrics[metric_columns].to_numpy()
            ).all(),

        "MAE nonnegative":
            metrics["MAE"].ge(0).all(),

        "RMSE nonnegative":
            metrics["RMSE"].ge(0).all(),

        "WAPE nonnegative":
            metrics["WAPE"].ge(0).all(),

        "RMSE greater than or equal to MAE":
            (
                metrics["RMSE"]
                >= metrics["MAE"] - 1e-8
            ).all(),

        "MASE coverage within valid range":
            metrics["MASECoveragePct"]
            .between(0, 100).all(),

        "Two primary baseline leaders":
            ranking["PrimaryRank"].eq(1).sum() == 2,

        "Naive improvement equals zero":
            np.allclose(
                ranking.loc[
                    ranking["Model"].eq("Naive"),
                    [
                        "MAEImprovementPct",
                        "RMSEImprovementPct",
                        "WAPEImprovementPct",
                    ],
                ],
                0,
            ),

        "Unique product evaluation keys":
            not products.duplicated(
                ["Frequency", "Model", "StockCode"]
            ).any(),

        "Product comparison counts reconcile":
            (
                product_summary["BetterProducts"]
                + product_summary["EqualProducts"]
                + product_summary["WorseProducts"]
            ).eq(product_summary["Products"]).all(),

        "Nine product comparison summaries":
            len(product_summary) == 9,

        "Unique period evaluation keys":
            not periods.duplicated(
                ["Frequency", "Model", "Period"]
            ).any(),

        "Nine aggregate evaluation results":
            len(aggregate) == 9,

        "Period demand nonnegative":
            periods["ActualQuantity"].ge(0).all(),

        "Period predictions nonnegative":
            periods["PredictedQuantity"].ge(0).all(),
    }

    for (frequency, dataset), group in metrics.groupby(
        ["Frequency", "Dataset"]
    ):

        prefix = f"{frequency} {dataset}"

        checks[f"{prefix}: identical observation counts"] = (
            group["Observations"].nunique() == 1
        )

        checks[f"{prefix}: identical product counts"] = (
            group["Products"].nunique() == 1
        )

        checks[f"{prefix}: identical actual quantities"] = (
            group["ActualQuantity"].nunique() == 1
        )

        checks[f"{prefix}: identical MASE coverage"] = (
            group["MASECoveragePct"].nunique() == 1
        )

    for row in ranking.itertuples(index=False):

        product_group = products.loc[
            products["Frequency"].eq(row.Frequency)
            & products["Model"].eq(row.Model)
        ]

        period_group = periods.loc[
            periods["Frequency"].eq(row.Frequency)
            & periods["Model"].eq(row.Model)
        ]

        prefix = f"{row.Frequency} {row.Model}"

        checks[f"{prefix}: product observations reconcile"] = (
            product_group["Observations"].sum()
            == row.Observations
        )

        checks[f"{prefix}: product MAE reconciles"] = (
            np.isclose(
                product_group["TotalAbsoluteError"].sum()
                / row.Observations,
                row.MAE,
            )
        )

        checks[f"{prefix}: actual period quantity reconciles"] = (
            np.isclose(
                period_group["ActualQuantity"].sum(),
                row.ActualQuantity,
            )
        )

        checks[f"{prefix}: predicted period quantity reconciles"] = (
            np.isclose(
                period_group["PredictedQuantity"].sum(),
                row.PredictedQuantity,
            )
        )

    validation = pd.DataFrame([
        {
            "Check": name,
            "Status": "PASSED" if passed else "FAILED",
        }
        for name, passed in checks.items()
    ])

    print("\nCONSOLIDATED COMPARISON VALIDATION")
    print("=" * 70)

    print(validation.to_string(index=False))

    passed = validation["Status"].eq("PASSED").sum()

    print(
        f"\nValidation checks passed: "
        f"{passed}/{len(validation)}"
    )

    if passed != len(validation):

        raise AssertionError(
            "Baseline comparison validation failed"
        )

    return validation


def save_reports(reports):
    """Save consolidated forecasting reports."""

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    for filename, data in reports.items():

        path = REPORT_DIR / filename

        data.to_csv(
            path,
            index=False,
        )

        print(
            f"Saved: {path.name} | "
            f"Rows: {len(data):,}"
        )


def save_figure(fig, filename):
    """Save and close a forecasting visualization."""

    FIGURE_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    path = FIGURE_DIR / filename

    fig.tight_layout()

    fig.savefig(
        path,
        dpi=180,
        bbox_inches="tight",
    )

    plt.close(fig)

    print(f"Saved figure: {path.name}")

    return path


def plot_metric_comparison(ranking, metric):
    """Compare one metric separately for each frequency."""

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(14, 5),
    )

    for ax, frequency in zip(
        axes,
        FREQUENCY_NAMES,
    ):

        data = (
            ranking.loc[
                ranking["Frequency"].eq(frequency)
            ]
            .sort_values(metric)
        )

        ax.barh(
            data["Model"],
            data[metric],
            color="#3978B5",
        )

        ax.invert_yaxis()

        ax.set_title(
            FREQUENCY_NAMES[frequency]
        )

        ax.set_xlabel(metric)

        ax.grid(
            axis="x",
            alpha=0.2,
        )

    fig.suptitle(
        f"Validation {metric} comparison"
    )

    return save_figure(
        fig,
        f"{metric.lower()}_comparison.png",
    )


def plot_bias_comparison(ranking):
    """Visualize systematic overforecasting and underforecasting."""

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(14, 5),
    )

    for ax, frequency in zip(
        axes,
        FREQUENCY_NAMES,
    ):

        data = ranking.loc[
            ranking["Frequency"].eq(frequency)
        ]

        colors = np.where(
            data["BiasPct"].ge(0),
            "#D97706",
            "#3978B5",
        )

        ax.barh(
            data["Model"],
            data["BiasPct"],
            color=colors,
        )

        ax.axvline(
            0,
            color="black",
            linewidth=1,
        )

        ax.set_title(
            FREQUENCY_NAMES[frequency]
        )

        ax.set_xlabel("Forecast bias (%)")

        ax.grid(
            axis="x",
            alpha=0.2,
        )

    fig.suptitle(
        "Validation forecast bias"
    )

    return save_figure(
        fig,
        "forecast_bias_comparison.png",
    )


def plot_naive_improvement(ranking):
    """Visualize relative MAE improvement over naive forecasting."""

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(14, 5),
    )

    for ax, frequency in zip(
        axes,
        FREQUENCY_NAMES,
    ):

        data = (
            ranking.loc[
                ranking["Frequency"].eq(frequency)
            ]
            .sort_values("MAEImprovementPct")
        )

        colors = np.where(
            data["MAEImprovementPct"].ge(0),
            "#26845B",
            "#B94A48",
        )

        ax.barh(
            data["Model"],
            data["MAEImprovementPct"],
            color=colors,
        )

        ax.axvline(
            0,
            color="black",
            linewidth=1,
        )

        ax.set_title(
            FREQUENCY_NAMES[frequency]
        )

        ax.set_xlabel(
            "MAE improvement over naive (%)"
        )

        ax.grid(
            axis="x",
            alpha=0.2,
        )

    fig.suptitle(
        "Relative baseline forecasting improvement"
    )

    return save_figure(
        fig,
        "naive_improvement.png",
    )


def plot_aggregate_forecast(
    periods,
    ranking,
    frequency,
):
    """Plot aggregate actual demand and leading baseline forecasts."""

    best_model = ranking.loc[
        ranking["Frequency"].eq(frequency)
        & ranking["PrimaryRank"].eq(1),
        "Model",
    ].iloc[0]

    selected = periods.loc[
        periods["Frequency"].eq(frequency)
        & periods["Model"].eq(best_model)
    ].sort_values("Period")

    naive = periods.loc[
        periods["Frequency"].eq(frequency)
        & periods["Model"].eq("Naive")
    ].sort_values("Period")

    fig, ax = plt.subplots(
        figsize=(14, 5),
    )

    ax.plot(
        selected["Period"],
        selected["ActualQuantity"],
        label="Actual demand",
        color="#263238",
        linewidth=1.8,
    )

    ax.plot(
        selected["Period"],
        selected["PredictedQuantity"],
        label=best_model,
        color="#26845B",
        linewidth=1.5,
    )

    if best_model != "Naive":

        ax.plot(
            naive["Period"],
            naive["PredictedQuantity"],
            label="Naive",
            color="#D97706",
            linestyle="--",
            alpha=0.8,
        )

    ax.set_title(
        f"{FREQUENCY_NAMES[frequency]} aggregate demand"
    )

    ax.set_xlabel("Validation period")

    ax.set_ylabel("Units sold")

    ax.legend()

    ax.grid(alpha=0.2)

    fig.autofmt_xdate()

    return save_figure(
        fig,
        f"{FREQUENCY_NAMES[frequency].lower()}_actual_vs_forecast.png",
    )


def plot_product_comparison(product_summary):
    """Show product-level wins, ties and losses versus naive."""

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(15, 5),
    )

    for ax, frequency in zip(
        axes,
        FREQUENCY_NAMES,
    ):

        data = product_summary.loc[
            product_summary["Frequency"].eq(frequency)
        ]

        better = (
            data["BetterProducts"]
            / data["Products"]
            * 100
        )

        equal = (
            data["EqualProducts"]
            / data["Products"]
            * 100
        )

        worse = (
            data["WorseProducts"]
            / data["Products"]
            * 100
        )

        ax.barh(
            data["Model"],
            better,
            label="Better",
            color="#26845B",
        )

        ax.barh(
            data["Model"],
            equal,
            left=better,
            label="Equal",
            color="#9CA3AF",
        )

        ax.barh(
            data["Model"],
            worse,
            left=better + equal,
            label="Worse",
            color="#B94A48",
        )

        ax.set_xlim(0, 100)

        ax.set_title(
            FREQUENCY_NAMES[frequency]
        )

        ax.set_xlabel("Products (%)")

        ax.legend(loc="lower right")

    fig.suptitle(
        "Product-level MAE comparison against naive"
    )

    return save_figure(
        fig,
        "product_level_comparison.png",
    )


def create_visualizations(
    ranking,
    periods,
    product_summary,
):
    """Generate essential baseline comparison figures."""

    paths = []

    for metric in [
        "MAE",
        "RMSE",
        "WAPE",
        "MASE",
    ]:

        paths.append(
            plot_metric_comparison(
                ranking,
                metric,
            )
        )

    paths.append(
        plot_bias_comparison(ranking)
    )

    paths.append(
        plot_naive_improvement(ranking)
    )

    for frequency in FREQUENCY_NAMES:

        paths.append(
            plot_aggregate_forecast(
                periods,
                ranking,
                frequency,
            )
        )

    paths.append(
        plot_product_comparison(
            product_summary
        )
    )

    return paths


def validate_figures(paths):
    """Verify that every generated figure is readable."""

    records = []

    for path in paths:

        with Image.open(path) as image:

            image.verify()

        with Image.open(path) as image:

            image.load()

            width, height = image.size

        passed = (
            path.stat().st_size > 0
            and width >= 800
            and height >= 400
        )

        records.append({
            "Figure": path.name,
            "Width": width,
            "Height": height,
            "Status": "PASSED" if passed else "FAILED",
        })

    validation = pd.DataFrame(records)

    if len(validation) != 9:

        raise AssertionError(
            "Expected nine forecasting figures"
        )

    if not validation["Status"].eq("PASSED").all():

        raise AssertionError(
            "Forecasting figure validation failed"
        )

    return validation


def main():
    """Run consolidated baseline forecasting analysis."""

    start_time = perf_counter()

    print("RETAIL BASELINE FORECASTING COMPARISON")
    print("=" * 70)

    all_metrics = []

    all_products = []

    all_periods = []

    for frequency in FREQUENCY_NAMES:

        metrics, products, periods = evaluate_frequency(
            frequency
        )

        all_metrics.append(metrics)

        all_products.append(products)

        all_periods.append(periods)

        gc.collect()

    metrics = pd.concat(
        all_metrics,
        ignore_index=True,
    )

    products = pd.concat(
        all_products,
        ignore_index=True,
    )

    periods = pd.concat(
        all_periods,
        ignore_index=True,
    )

    ranking = rank_validation_models(
        metrics
    )

    products, product_summary = (
        summarize_product_comparison(
            products
        )
    )

    aggregate = evaluate_aggregate_demand(
        periods
    )

    validation = validate_comparison(
        metrics,
        ranking,
        products,
        product_summary,
        periods,
        aggregate,
    )

    leaders = ranking.loc[
        ranking["PrimaryRank"].eq(1)
    ].copy()

    reports = {
        "baseline_model_metrics.csv": metrics,
        "baseline_validation_ranking.csv": ranking,
        "baseline_leaders.csv": leaders,
        "product_forecast_metrics.csv": products,
        "product_model_comparison.csv": product_summary,
        "aggregate_demand_forecasts.csv": periods,
        "aggregate_forecast_metrics.csv": aggregate,
        "baseline_comparison_validation.csv": validation,
    }

    print("\nSAVING REPORTS")
    print("=" * 70)

    save_reports(reports)

    print("\nGENERATING VISUALIZATIONS")
    print("=" * 70)

    figure_paths = create_visualizations(
        ranking,
        periods,
        product_summary,
    )

    figure_validation = validate_figures(
        figure_paths
    )

    save_reports({
        "forecast_visualization_validation.csv":
            figure_validation,
    })

    display_columns = [
        "Frequency",
        "PrimaryRank",
        "Model",
        "MAE",
        "RMSE",
        "WAPE",
        "MASE",
        "MASECoveragePct",
        "BiasPct",
        "MAEImprovementPct",
    ]

    print("\nVALIDATION MODEL RANKING")
    print("=" * 70)

    print(
        ranking[display_columns]
        .round(4)
        .to_string(index=False)
    )

    print("\nLEADING BASELINES BY VALIDATION MAE")
    print("=" * 70)

    print(
        leaders[display_columns]
        .round(4)
        .to_string(index=False)
    )

    elapsed = perf_counter() - start_time

    print(f"\nBaseline configurations: {len(ranking)}")

    print(f"Evaluation results: {len(metrics)}")

    print(f"CSV reports generated: {len(reports) + 1}")

    print(f"Figures generated: {len(figure_paths)}")

    print(
        f"Comparison validation checks: "
        f"{len(validation)}"
    )

    print(
        f"Figure validation checks: "
        f"{len(figure_validation)}"
    )

    print(f"Execution time: {elapsed:.4f} seconds")

    print("\nTest dataset used: NO")

    print(
        "\nBASELINE FORECASTING COMPARISON COMPLETED"
    )


if __name__ == "__main__":
    main()
