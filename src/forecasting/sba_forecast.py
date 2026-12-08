
"""Syntetos-Boylan Approximation demand forecasting."""

from time import perf_counter

import numpy as np
import pandas as pd

from src.forecasting.croston_forecast import (
    CROSTON_ALPHA_VALUES,
    SUPPORTED_FREQUENCIES,
    forecast_croston_sequence,
    create_croston_predictions,
    run_croston_forecasting,
)

from src.forecasting.exponential_smoothing import (
    validate_alpha,
)


# ==========================================================
# CORE SBA FORECASTING
# ==========================================================


def forecast_sba_sequence(
    actual,
    alpha,
    initial_state=None,
):
    """Generate bias-corrected Croston forecasts."""

    return forecast_croston_sequence(
        actual=actual,
        alpha=alpha,
        initial_state=initial_state,
        corrected=True,
    )


def create_sba_predictions(
    data,
    frequency,
    alpha,
    initial_states=None,
):
    """Generate product-level SBA forecasts."""

    return create_croston_predictions(
        data=data,
        frequency=frequency,
        alpha=alpha,
        initial_states=initial_states,
        corrected=True,
    )


# ==========================================================
# SYNTHETIC ALGORITHM VERIFICATION
# ==========================================================


def validate_sba_algorithm():
    """Verify correction, state continuity and temporal safety."""

    actual = np.array(
        [0, 0, 12, 0, 0, 0, 8, 0],
        dtype=np.float64,
    )

    checks = {}

    for alpha in CROSTON_ALPHA_VALUES:

        alpha = validate_alpha(alpha)

        factor = 1 - alpha / 2

        croston, croston_state = (
            forecast_croston_sequence(
                actual,
                alpha,
            )
        )

        sba, sba_state = forecast_sba_sequence(
            actual,
            alpha,
        )

        prefix = f"Alpha {alpha:.2f}"

        checks[f"{prefix}: correction factor correct"] = (
            np.allclose(
                sba,
                factor * croston,
            )
        )

        checks[f"{prefix}: identical internal states"] = (
            np.allclose(
                croston_state,
                sba_state,
            )
        )

        checks[f"{prefix}: nonnegative forecasts"] = (
            (sba >= 0).all()
        )

        checks[f"{prefix}: finite forecasts"] = (
            np.isfinite(sba).all()
        )

        checks[f"{prefix}: no forecast inflation"] = (
            (sba <= croston + 1e-12).all()
        )

        checks[f"{prefix}: no initialization leakage"] = (
            np.allclose(sba[:3], 0)
        )

        changed = actual.copy()

        changed[5:] += 10000

        modified, _ = forecast_sba_sequence(
            changed,
            alpha,
        )

        checks[f"{prefix}: temporal independence"] = (
            np.allclose(
                sba[:6],
                modified[:6],
            )
        )

        first, state = forecast_sba_sequence(
            actual[:5],
            alpha,
        )

        second, continued_state = (
            forecast_sba_sequence(
                actual[5:],
                alpha,
                initial_state=state,
            )
        )

        checks[f"{prefix}: state continuation"] = (
            np.allclose(
                np.concatenate([first, second]),
                sba,
            )
            and np.allclose(
                continued_state,
                sba_state,
            )
        )

    predicted, _ = forecast_sba_sequence(
        actual,
        alpha=0.2,
    )

    checks["Manual first positive forecast correct"] = (
        np.isclose(predicted[3], 3.6)
    )

    checks["Manual updated forecast correct"] = (
        np.isclose(predicted[7], 3.15)
    )

    zero, zero_state = forecast_sba_sequence(
        [0, 0, 0, 0],
        alpha=0.2,
    )

    checks["All-zero demand remains zero"] = (
        np.allclose(zero, 0)
        and zero_state == (0.0, 0.0, 4)
    )

    constant, _ = forecast_sba_sequence(
        [10, 10, 10, 10],
        alpha=0.2,
    )

    checks["Constant demand correction correct"] = (
        np.allclose(
            constant[1:],
            9.0,
        )
    )

    for name, passed in checks.items():

        print(
            f"{'PASSED' if passed else 'FAILED'}"
            f" | {name}"
        )

    if not all(checks.values()):
        raise AssertionError(
            "SBA algorithm verification failed."
        )

    return len(checks)


# ==========================================================
# MODEL EVALUATION
# ==========================================================


def run_sba_forecasting(frequency):
    """Evaluate SBA using the shared Croston pipeline."""

    return run_croston_forecasting(
        frequency=frequency,
        corrected=True,
    )


# ==========================================================
# MAIN EXECUTION
# ==========================================================


def main():

    started = perf_counter()

    print("=" * 70)

    print("SYNTETOS-BOYLAN APPROXIMATION FORECASTING")

    print("=" * 70)

    total_checks = validate_sba_algorithm()

    results = []

    for frequency in SUPPORTED_FREQUENCIES:

        metrics, checks = run_sba_forecasting(
            frequency
        )

        results.extend(metrics)

        total_checks += checks

    comparison = pd.DataFrame(results)

    columns = [
        "Frequency",
        "Dataset",
        "Model",
        "Alpha",
        "Observations",
        "MAE",
        "RMSE",
        "WAPE",
        "MASE",
        "BiasPct",
    ]

    print("\nCOMPLETE SBA EVALUATION")

    print(
        comparison[columns]
        .round(4)
        .to_string(index=False)
    )

    validation = comparison.loc[
        comparison["Dataset"].eq("Validation")
    ].sort_values(
        ["Frequency", "MAE", "RMSE", "Alpha"]
    )

    print("\nVALIDATION RANKING")

    print(
        validation[columns]
        .round(4)
        .to_string(index=False)
    )

    leaders = validation.groupby(
        "Frequency",
        sort=False,
    ).head(1)

    print("\nLEADING SBA CONFIGURATIONS")

    print(
        leaders[columns]
        .round(4)
        .to_string(index=False)
    )

    print("\n" + "=" * 70)

    print(
        f"Candidate configurations: "
        f"{len(CROSTON_ALPHA_VALUES) * len(SUPPORTED_FREQUENCIES)}"
    )

    print(
        f"Evaluation results: {len(comparison)}"
    )

    print(
        f"Validation checks passed: {total_checks}"
    )

    print("Test dataset used: NO")

    print(
        f"Total execution time: "
        f"{perf_counter() - started:.4f} seconds"
    )

    print("SBA FORECASTING COMPLETED")

    print("=" * 70)


if __name__ == "__main__":
    main()
