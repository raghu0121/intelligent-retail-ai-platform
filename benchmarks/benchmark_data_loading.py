
# ============================================
# INTELLIGENT RETAIL AI PLATFORM
# DATA LOADING PERFORMANCE BENCHMARK
# ============================================

import pandas as pd
import time
import gc
import statistics
import io

from contextlib import redirect_stdout

from src.etl.data_loader import (
    load_retail_data,
    RAW_DATA_PATH
)

from src.etl.data_cleaner import clean_retail_data

from src.etl.data_storage import (
    load_processed_data,
    PARQUET_PATH
)


REPETITIONS = 3

CSV_PATH = PARQUET_PATH.with_name(
    "benchmark_cleaned_retail_data.csv"
)


def benchmark_operation(name, operation):
    """
    Execute an operation multiple times
    and calculate performance statistics.
    """

    timings = []

    print("\n" + "=" * 60)
    print(name)
    print("=" * 60)

    for run in range(1, REPETITIONS + 1):

        gc.collect()

        print(
            f"Running experiment {run}/{REPETITIONS}...",
            flush=True
        )

        # Suppress detailed pipeline output
        with redirect_stdout(io.StringIO()):

            start_time = time.perf_counter()

            df = operation()

            elapsed_time = (
                time.perf_counter() - start_time
            )

        timings.append(elapsed_time)

        print(f"Rows loaded: {len(df)}")
        print(f"Execution time: {elapsed_time:.4f} seconds")

        del df

    return {
        "Operation": name,
        "Runs": REPETITIONS,
        "Average Seconds": statistics.mean(timings),
        "Median Seconds": statistics.median(timings),
        "Minimum Seconds": min(timings),
        "Maximum Seconds": max(timings)
    }


def load_and_clean_excel():

    raw_df = load_retail_data()

    return clean_retail_data(raw_df)


def load_cleaned_csv():

    return pd.read_csv(
        CSV_PATH,
        dtype={
            "Invoice": "string",
            "StockCode": "string",
            "Description": "string",
            "Customer ID": "Int64"
        },
        parse_dates=["InvoiceDate"]
    )


def get_file_size(file_path):

    return file_path.stat().st_size / (1024 ** 2)


if __name__ == "__main__":

    print("=" * 60)
    print("INTELLIGENT RETAIL AI PLATFORM")
    print("DATA LOADING PERFORMANCE BENCHMARK")
    print("=" * 60)

    # Generate CSV using the same cleaned dataset
    cleaned_df = load_processed_data()

    print("\nPreparing CSV benchmark dataset...")

    cleaned_df.to_csv(
        CSV_PATH,
        index=False
    )

    # Verify CSV and Parquet data equivalence
    csv_df = load_cleaned_csv()

    pd.testing.assert_frame_equal(
        cleaned_df,
        csv_df,
        check_dtype=False,
        check_exact=True
    )

    print("CSV and Parquet data equivalence: PASSED")

    del cleaned_df
    del csv_df

    # Execute performance experiments
    results = []

    results.append(
        benchmark_operation(
            "Raw Excel Loading",
            load_retail_data
        )
    )

    results.append(
        benchmark_operation(
            "Excel Loading and Cleaning",
            load_and_clean_excel
        )
    )

    results.append(
        benchmark_operation(
            "Cleaned CSV Loading",
            load_cleaned_csv
        )
    )

    results.append(
        benchmark_operation(
            "Cleaned Parquet Loading",
            load_processed_data
        )
    )

    # Create benchmark results table
    results_df = pd.DataFrame(results)

    print("\n" + "=" * 60)
    print("PERFORMANCE BENCHMARK RESULTS")
    print("=" * 60)

    print(
        results_df.round(4).to_string(index=False)
    )

    # Compare storage sizes
    excel_size = get_file_size(RAW_DATA_PATH)
    csv_size = get_file_size(CSV_PATH)
    parquet_size = get_file_size(PARQUET_PATH)

    print("\nFILE SIZE COMPARISON")

    print(f"Raw Excel: {excel_size:.2f} MiB")
    print(f"Cleaned CSV: {csv_size:.2f} MiB")
    print(f"Cleaned Parquet: {parquet_size:.2f} MiB")

    # Compare equivalent cleaned datasets
    csv_time = results[2]["Average Seconds"]
    parquet_time = results[3]["Average Seconds"]

    speedup = csv_time / parquet_time

    storage_reduction = (
        1 - parquet_size / csv_size
    ) * 100

    print("\nCSV VS PARQUET COMPARISON")

    print(f"Parquet loading speed ratio: {speedup:.2f}x")

    print(
        f"Parquet storage reduction: "
        f"{storage_reduction:.2f}%"
    )

    print("\nPerformance benchmarking completed!")
