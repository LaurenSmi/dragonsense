from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests
from statsmodels.graphics.gofplots import qqplot
from statsmodels.tsa.stattools import acf
from detect_stroke import FEATURE_COLUMNS
from patsy import bs

BASE_DIR = Path(__file__).resolve().parent

FRAME_CSV = BASE_DIR / "frame_measurements.csv"

OUTPUT_DIR = BASE_DIR / "learning_outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

IDENTITY_COLUMNS = [
    "paddler_id",
    "session_id",
    "video_id",
]

KEY_COLUMNS = IDENTITY_COLUMNS + [
    "is_catch",
    "stroke_number",
    "stroke_progress_percent",
]

def safe_numeric(series):
    """Convert a column to numeric and treat blanks/infinities as missing."""
    return pd.to_numeric(series, errors="coerce").replace([np.inf, -np.inf], np.nan)


def load_frame_data():
    if FRAME_CSV.exists():
        df = pd.read_csv(FRAME_CSV)
    else:
        raise FileNotFoundError(
            f"Could not find {FRAME_CSV.name} or any "
            "frame_measurements_*.csv files. Export one row per video frame "
            "from your MediaPipe script first."
        )

    required = {"time_seconds", *IDENTITY_COLUMNS, *FEATURE_COLUMNS, "is_catch", "stroke_moment"}
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(
            "frame_measurements.csv is missing these columns:\n  "
            + "\n  ".join(missing)
            + "\nSee the export snippet in the instructions."
        )

    df["time_seconds"] = safe_numeric(df["time_seconds"])
    for column in FEATURE_COLUMNS:
        df[column] = safe_numeric(df[column])

    df = df.dropna(subset=["time_seconds", *IDENTITY_COLUMNS]).copy()
    df = df.sort_values(IDENTITY_COLUMNS + ["time_seconds"]).reset_index(drop=True)

    if df.empty:
        raise ValueError("No usable frame rows were found.")

    return df



def segment_all_videos(frames):
    """Create strokes with both global and phase-relative progress."""

    all_strokes = []
    catch_rows = []

    for identity, group in frames.groupby(
        IDENTITY_COLUMNS, dropna=False, sort=False
    ):
        group = group.sort_values("time_seconds").reset_index(drop=True)

        catch_flags = (
            group["is_catch"]
            .astype(str)
            .str.strip()
            .str.lower()
            .isin(["true", "1", "yes"])
        )

        catches = np.flatnonzero(catch_flags.to_numpy())

        for catch_number, frame_idx in enumerate(catches, start=1):
            catch_rows.append({
                **dict(zip(IDENTITY_COLUMNS, identity)),
                "catch_number": catch_number,
                "frame_index": int(frame_idx),
                "time_seconds": float(
                    group.loc[frame_idx, "time_seconds"]
                ),
            })

        for stroke_number, (start_idx, end_idx) in enumerate(
            zip(catches, catches[1:]), start=1
        ):

            if end_idx - start_idx < 3:
                continue

            stroke = group.iloc[start_idx:end_idx].copy()

            catch_time = float(group.loc[start_idx, "time_seconds"])
            next_catch_time = float(group.loc[end_idx, "time_seconds"])

            # Find Exit and Setup events within this stroke.
            moments = (
                stroke["stroke_moment"]
                .fillna("")
                .astype(str)
                .str.strip()
                .str.lower()
            )

            exit_rows = np.flatnonzero(
                (moments == "exit").to_numpy()
            )

            setup_rows = np.flatnonzero(
                (moments == "setup").to_numpy()
            )

            if len(exit_rows) != 1 or len(setup_rows) != 1:
                print(
                    f"Skipping {identity}, stroke {stroke_number}: "
                    "missing or duplicate Exit/Setup events."
                )
                continue

            exit_idx = exit_rows[0]
            setup_idx = setup_rows[0]

            exit_time = float(
                stroke.iloc[exit_idx]["time_seconds"]
            )

            setup_time = float(
                stroke.iloc[setup_idx]["time_seconds"]
            )

            # Check that all phase boundaries occur in order.
            if not (
                catch_time < exit_time < setup_time < next_catch_time
            ):
                print(
                    f"Skipping {identity}, stroke {stroke_number}: "
                    "invalid phase boundary ordering."
                )
                continue

            # Overall stroke progress.
            duration = next_catch_time - catch_time

            stroke["stroke_progress"] = (
                (stroke["time_seconds"] - catch_time) / duration
            )

            # Assign phases and calculate progress within each phase.
            stroke["stroke_phase"] = np.select(
                [
                    stroke["time_seconds"] < exit_time,
                    stroke["time_seconds"] < setup_time,
                ],
                [
                    "Pull",
                    "Recovery",
                ],
                default="Setup",
            )

            stroke["phase_progress"] = np.nan

            phase_boundaries = {
                "Pull": (catch_time, exit_time),
                "Recovery": (exit_time, setup_time),
                "Setup": (setup_time, next_catch_time),
            }

            for phase, (phase_start, phase_end) in phase_boundaries.items():

                mask = stroke["stroke_phase"] == phase

                stroke.loc[mask, "phase_progress"] = (
                    stroke.loc[mask, "time_seconds"] - phase_start
                ) / (phase_end - phase_start)

            stroke_id = (
                f"{identity[0]}_{identity[1]}_{identity[2]}_"
                f"stroke_{stroke_number}"
            )

            stroke["stroke_number"] = stroke_number
            stroke["stroke_id"] = stroke_id

            all_strokes.append({
                "identity": identity,
                "stroke_number": stroke_number,
                "stroke_id": stroke_id,
                "start_time_seconds": catch_time,
                "end_time_seconds": next_catch_time,
                "duration_seconds": duration,
                "exit_time_seconds": exit_time,
                "setup_time_seconds": setup_time,
                "frames": stroke,
            })

    pd.DataFrame(catch_rows).to_csv(
        OUTPUT_DIR / "detected_catches.csv",
        index=False,
    )

    if not all_strokes:
        raise RuntimeError(
            "No complete strokes with valid phase boundaries found."
        )

    return all_strokes

def build_long_stroke_dataset(strokes):
    """Combine non-overlapping stroke frames into a long-format dataset."""

    stroke_frames = []

    for stroke in strokes:
        frame_data = stroke["frames"].copy()

        identity = stroke["identity"]

        for column, value in zip(IDENTITY_COLUMNS, identity):
            frame_data[column] = value

        frame_data["stroke_id"] = stroke["stroke_id"]
        frame_data["stroke_number"] = stroke["stroke_number"]

        stroke_frames.append(frame_data)

    if not stroke_frames:
        raise RuntimeError("No stroke measurements available.")

    frames = pd.concat(stroke_frames, ignore_index=True)

    # Check that no physical video frame has been assigned to two strokes.
    if "frame_index" in frames.columns:
        duplicate_count = frames.duplicated(
            subset=IDENTITY_COLUMNS + ["frame_index"]
        ).sum()

        if duplicate_count:
            raise RuntimeError(
                f"Found {duplicate_count} duplicated video frames "
                "across strokes. Check stroke segmentation."
            )

    long_data = frames.melt(
        id_vars=[
            *IDENTITY_COLUMNS,
            "stroke_id",
            "stroke_number",
            "time_seconds",
            "stroke_progress",
            "stroke_phase",
            "phase_progress",
        ],
        value_vars=FEATURE_COLUMNS,
        var_name="measurement",
        value_name="value",
    )

    long_data["value"] = safe_numeric(long_data["value"])

    long_data = long_data.dropna(
        subset=["value"]
    ).copy()

    long_data.to_csv(
        OUTPUT_DIR / "stroke_frame_measurements_long.csv",
        index=False,
    )

    return long_data

# - progress_c estimates the linear relationship between stroke progress and the measurement.
# - I(progress_c ** 2) captures a curved relationship.
# - groups=data["paddler_id"] accounts for differences between paddlers.
# - vc_formula accounts for repeated observations within individual strokes.

def fit_mixed_models(long_data):
    """Fit one spline mixed-effects model per measurement."""

    results = []
    fitted_models = {}
    model_datasets = {}

    paddler_count = long_data["paddler_id"].nunique()
    stroke_count = long_data["stroke_id"].nunique()

    if paddler_count < 3:
        raise RuntimeError(
            f"Only {paddler_count} paddler(s) found. "
            "Collect more independent paddlers."
        )

    if stroke_count < 5:
        raise RuntimeError(
            f"Only {stroke_count} strokes found. "
            "Collect more strokes before fitting these models."
        )

    for measurement in FEATURE_COLUMNS:

        data = long_data[
            long_data["measurement"] == measurement
        ].copy().reset_index(drop=True)

        if len(data) < 30:
            print(f"Skipping {measurement}: too few observations.")
            continue

        try:
            model = smf.mixedlm(
                formula=(
                    "value ~ bs("
                    "stroke_progress, "
                    "df=5, "
                    "degree=3, "
                    "include_intercept=False, "
                    "lower_bound=0, "
                    "upper_bound=1"
                    ")"
                ),
                data=data,
                groups=data["paddler_id"],
                re_formula="1",
                vc_formula={
                    "stroke": "0 + C(stroke_id)"
                },
            )

            fitted = model.fit(
                reml=False,
                method="lbfgs",
                maxiter=1000,
            )

            print(f"\n{measurement}")
            print(fitted.summary())

            if not fitted.converged:
                print(
                    f"WARNING: {measurement} did not converge. "
                    "Interpret its results cautiously."
                )
            else:
                # Save residuals and fitted values for diagnostics.
                data["residual"] = np.asarray(fitted.resid)
                data["fitted"] = np.asarray(fitted.fittedvalues)

                # Find the 20 largest absolute residuals.
                extreme_frames = (
                    data.assign(
                        absolute_residual=lambda x: x["residual"].abs()
                    )
                    .nlargest(20, "absolute_residual")
                )

                print(f"\nLargest residuals for {measurement}:")

                print(
                    extreme_frames[
                        [
                            "paddler_id",
                            "session_id",
                            "video_id",
                            "stroke_id",
                            "time_seconds",
                            "stroke_progress",
                            "value",
                            "fitted",
                            "residual",
                        ]
                    ].to_string(index=False)
                )

            # Save model and observations for plotting.
            fitted_models[measurement] = fitted
            model_datasets[measurement] = data

            # Save the full model summary.
            summary_path = (
                OUTPUT_DIR / f"model_{measurement}.txt"
            )

            summary_path.write_text(
                fitted.summary().as_text(),
                encoding="utf-8",
            )

            # Extract all fixed-effect spline coefficients.
            confidence_intervals = fitted.conf_int()

            for term in fitted.fe_params.index:

                results.append({
                    "measurement": measurement,
                    "term": term,
                    "coefficient": fitted.fe_params.loc[term],
                    "standard_error": fitted.bse_fe.loc[term],
                    "p_value": fitted.pvalues.loc[term],
                    "ci_lower": confidence_intervals.loc[term, 0],
                    "ci_upper": confidence_intervals.loc[term, 1],
                    "paddler_count": data["paddler_id"].nunique(),
                    "stroke_count": data["stroke_id"].nunique(),
                    "observation_count": len(data),
                    "converged": fitted.converged,
                })

        except Exception as error:
            print(
                f"Could not fit model for {measurement}: {error}"
            )

    if not results:
        raise RuntimeError(
            "No mixed models were successfully fitted."
        )

    results_df = pd.DataFrame(results)

    # Adjust p-values across measurements separately for each
    # corresponding spline coefficient.
    results_df["fdr_adjusted_p_value"] = np.nan

    for term, indices in results_df.groupby("term").groups.items():

        valid_indices = [
            index for index in indices
            if pd.notna(results_df.loc[index, "p_value"])
        ]

        if valid_indices:
            adjusted = multipletests(
                results_df.loc[valid_indices, "p_value"],
                method="fdr_bh",
            )[1]

            results_df.loc[
                valid_indices,
                "fdr_adjusted_p_value",
            ] = adjusted

    results_df.to_csv(
        OUTPUT_DIR / "mixed_model_results.csv",
        index=False,
    )

    return results_df, fitted_models, model_datasets


def plot_individual_strokes(long_data, plot_dir):
    """Plot individual stroke trajectories, grouped by paddler."""

    for feature in FEATURE_COLUMNS:

        data = long_data[
            long_data["measurement"] == feature
        ].copy()

        fig, ax = plt.subplots(figsize=(11, 6))

        for paddler, paddler_data in data.groupby("paddler_id"):

            for stroke_id, stroke in paddler_data.groupby("stroke_id"):

                stroke = stroke.sort_values("stroke_progress")

                ax.plot(
                    stroke["stroke_progress"] * 100,
                    stroke["value"],
                    alpha=0.2,
                    linewidth=0.8,
                )

        ax.set_title(f"Individual Stroke Trajectories: {feature}")
        ax.set_xlabel("Stroke Progress (%)")
        ax.set_ylabel(feature)
        ax.grid(alpha=0.25)

        fig.tight_layout()
        fig.savefig(
            plot_dir / f"{feature}_individual_strokes.png",
            dpi=200,
        )
        plt.close(fig)

def plot_paddler_averages(long_data, plot_dir, bins=20):
    """Compare average stroke trajectories between paddlers."""

    for feature in FEATURE_COLUMNS:

        data = long_data[
            long_data["measurement"] == feature
        ].copy()

        data["progress_bin"] = pd.cut(
            data["stroke_progress"],
            bins=np.linspace(0, 1, bins + 1),
            labels=False,
            include_lowest=True,
        )

        # Average observations within each stroke and progress bin.
        stroke_means = (
            data.groupby(
                [
                    "paddler_id",
                    "session_id",
                    "video_id",
                    "stroke_id",
                    "progress_bin",
                ],
                observed=True,
            )["value"]
            .mean()
            .reset_index()
        )

        # Average stroke values for each paddler and progress bin.
        averages = (
            stroke_means.groupby(
                ["paddler_id", "progress_bin"],
                observed=True,
            )["value"]
            .mean()
            .reset_index()
        )

        fig, ax = plt.subplots(figsize=(10, 6))

        for paddler, group in averages.groupby("paddler_id"):

            group = group.sort_values("progress_bin")

            progress_percent = (
                (group["progress_bin"] + 0.5) / bins * 100
            )

            ax.plot(
                progress_percent,
                group["value"],
                marker="o",
                markersize=3,
                linewidth=2,
                label=str(paddler),
            )

        ax.set_title(f"Average Trajectory by Paddler: {feature}")
        ax.set_xlabel("Stroke Progress (%)")
        ax.set_ylabel(feature)
        ax.legend(title="Paddler")
        ax.grid(alpha=0.25)

        fig.tight_layout()
        fig.savefig(
            plot_dir / f"{feature}_paddler_averages.png",
            dpi=200,
        )
        plt.close(fig)

def plot_quad_mixed_model_curves(fitted_models, plot_dir):
    """Plot fixed-effect predictions from each converged model."""

    for feature, fitted in fitted_models.items():

        if not fitted.converged:
            print(f"Skipping fitted curve for {feature}: no convergence.")
            continue

        beta = fitted.fe_params

        intercept = beta["Intercept"]
        linear = beta["progress_c"]
        quadratic = beta["I(progress_c ** 2)"]

        x = np.linspace(-1, 1, 200)

        predicted = (
            intercept
            + linear * x
            + quadratic * x**2
        )

        fig, ax = plt.subplots(figsize=(10, 6))

        ax.plot(
            (x + 1) * 50,
            predicted,
            linewidth=2.5,
            label="Population-average prediction",
        )

        ax.set_title(f"Mixed Model Predicted Curve: {feature}")
        ax.set_xlabel("Stroke Progress (%)")
        ax.set_ylabel(feature)
        ax.legend()
        ax.grid(alpha=0.25)

        fig.tight_layout()
        fig.savefig(
            plot_dir / f"{feature}_mixed_model_curve.png",
            dpi=200,
        )
        plt.close(fig)

def plot_mixed_model_sin_curves(fitted_models, plot_dir):
    """Plot fixed-effect predictions from sinusoidal models."""

    for feature, fitted in fitted_models.items():

        if not fitted.converged:
            print(f"Skipping fitted curve for {feature}: no convergence.")
            continue

        beta = fitted.fe_params

        intercept = beta["Intercept"]
        sin_coef = beta["sin_progress"]
        cos_coef = beta["cos_progress"]

        # Generate one complete stroke from 0% to 100%.
        progress = np.linspace(0, 1, 200)

        predicted = (
            intercept
            + sin_coef * np.sin(2 * np.pi * progress)
            + cos_coef * np.cos(2 * np.pi * progress)
        )

        endpoint_difference = abs(predicted[0] - predicted[-1])

        print(
            f"{feature}: difference between 0% and 100% "
            f"predictions = {endpoint_difference:.3f}"
        )

        fig, ax = plt.subplots(figsize=(10, 6))

        ax.plot(
            progress * 100,
            predicted,
            linewidth=2.5,
            label="Population-average prediction",
        )

        ax.set_title(f"Sinusoidal Mixed Model: {feature}")
        ax.set_xlabel("Stroke Progress (%)")
        ax.set_ylabel(feature)
        ax.legend()
        ax.grid(alpha=0.25)

        fig.tight_layout()
        fig.savefig(
            plot_dir / f"{feature}_mixed_model_curve.png",
            dpi=200,
        )
        plt.close(fig)


def plot_mixed_model_curves(fitted_models, plot_dir):
    """Plot population-average spline predictions."""

    for feature, fitted in fitted_models.items():

        if not fitted.converged:
            print(f"Skipping {feature}: model did not converge.")
            continue

        # Generate a smooth stroke-progress timeline.
        progress = np.linspace(0, 1, 200)

        prediction_data = pd.DataFrame({
            "stroke_progress": progress
        })

        # Fixed-effect predictions only.
        predicted = fitted.predict(prediction_data)

        fig, ax = plt.subplots(figsize=(10, 6))

        ax.plot(
            progress * 100,
            predicted,
            linewidth=2.5,
            label="Population-average spline",
        )

        ax.set_title(f"Spline Mixed Model: {feature}")
        ax.set_xlabel("Stroke Progress (%)")
        ax.set_ylabel(feature)
        ax.legend()
        ax.grid(alpha=0.25)

        fig.tight_layout()

        fig.savefig(
            plot_dir / f"{feature}_mixed_model_curve.png",
            dpi=200,
        )

        plt.close(fig)


def plot_residuals_vs_fitted(
    fitted_models,
    model_datasets,
    plot_dir,
):
    """Plot model residuals against fitted values."""

    for feature, fitted in fitted_models.items():

        if not fitted.converged:
            continue

        data = model_datasets[feature].copy()

        data["residual"] = np.asarray(fitted.resid)
        data["fitted"] = np.asarray(fitted.fittedvalues)

        fig, ax = plt.subplots(figsize=(8, 5))

        ax.scatter(
            data["fitted"],
            data["residual"],
            alpha=0.2,
            s=10,
        )

        ax.axhline(0, linestyle="--", linewidth=1)

        ax.set_title(f"Residuals vs Fitted Values: {feature}")
        ax.set_xlabel("Fitted Values")
        ax.set_ylabel("Residuals")
        ax.grid(alpha=0.25)

        fig.tight_layout()
        fig.savefig(
            plot_dir / f"{feature}_residuals_vs_fitted.png",
            dpi=200,
        )
        plt.close(fig)

def plot_residual_qq(
    fitted_models,
    model_datasets,
    plot_dir,
):
    """Create Q-Q plots of model residuals."""

    for feature, fitted in fitted_models.items():

        if not fitted.converged:
            continue

        residuals = np.asarray(fitted.resid)
        residuals = residuals[np.isfinite(residuals)]

        fig, ax = plt.subplots(figsize=(6, 6))

        qqplot(
            residuals,
            line="s",
            ax=ax,
        )

        ax.set_title(f"Residual Q-Q Plot: {feature}")
        ax.set_xlabel("Theoretical Quantiles")
        ax.set_ylabel("Sample Quantiles (Residuals)")

        fig.tight_layout()
        fig.savefig(
            plot_dir / f"{feature}_residual_qq.png",
            dpi=200,
        )
        plt.close(fig)

def plot_residual_autocorrelation(
    fitted_models,
    model_datasets,
    plot_dir,
    max_lag=20,
):
    """Inspect frame-to-frame residual autocorrelation within strokes."""

    for feature, fitted in fitted_models.items():

        if not fitted.converged:
            continue

        data = model_datasets[feature].copy()

        data["residual"] = np.asarray(fitted.resid)

        stroke_acfs = []

        grouping_columns = [
            "paddler_id",
            "session_id",
            "video_id",
            "stroke_id",
        ]

        for _, stroke in data.groupby(grouping_columns):

            stroke = stroke.sort_values("time_seconds")

            residuals = stroke["residual"].dropna().to_numpy()

            if len(residuals) < 5:
                continue

            current_max_lag = min(
                max_lag,
                len(residuals) - 1,
            )

            stroke_acf = acf(
                residuals,
                nlags=current_max_lag,
                fft=True,
            )

            stroke_acfs.append(stroke_acf)

        if not stroke_acfs:
            continue

        # Use only lags available in every included stroke.
        common_length = min(
            len(values) for values in stroke_acfs
        )

        average_acf = np.mean(
            [
                values[:common_length]
                for values in stroke_acfs
            ],
            axis=0,
        )

        lags = np.arange(common_length)

        fig, ax = plt.subplots(figsize=(9, 5))

        ax.bar(
            lags,
            average_acf,
            width=0.7,
        )

        ax.axhline(0, color="black", linewidth=1)

        ax.set_title(
            f"Average Residual Autocorrelation: {feature}"
        )
        ax.set_xlabel("Frame Lag")
        ax.set_ylabel("Average Autocorrelation")
        ax.set_xticks(lags)
        ax.grid(axis="y", alpha=0.25)

        fig.tight_layout()
        fig.savefig(
            plot_dir / f"{feature}_residual_autocorrelation.png",
            dpi=200,
        )
        plt.close(fig)


def generate_reference_ranges(long_data, bins=20):
    """
    Generate empirical reference ranges for each measurement
    throughout the stroke.

    Each paddler contributes one average value per progress bin.
    """

    data = long_data.copy()

    data["progress_bin"] = pd.cut(
        data["stroke_progress"],
        bins=np.linspace(0, 1, bins + 1),
        labels=False,
        include_lowest=True,
    )

    # First average frames within each individual stroke.
    stroke_means = (
        data.groupby(
            [
                "measurement",
                "paddler_id",
                "stroke_id",
                "progress_bin",
            ],
            observed=True,
        )["value"]
        .mean()
        .reset_index()
    )

    # Then average strokes within each paddler.
    paddler_means = (
        stroke_means.groupby(
            ["measurement", "paddler_id", "progress_bin"],
            observed=True,
        )["value"]
        .mean()
        .reset_index()
    )

    # Calculate the distribution across paddlers.
    reference = (
        paddler_means.groupby(
            ["measurement", "progress_bin"],
            observed=True,
        )["value"]
        .agg(
            mean="mean",
            median="median",
            lower="min",
            upper="max",
            percentile_10=lambda x: x.quantile(0.10),
            percentile_90=lambda x: x.quantile(0.90),
            paddler_count="count",
        )
        .reset_index()
    )

    reference["progress_percent"] = (
        (reference["progress_bin"] + 0.5) / bins * 100
    )

    reference.to_csv(
        OUTPUT_DIR / "reference_ranges.csv",
        index=False,
    )

    return reference


def generate_phase_reference_ranges(long_data, bins=20):
    """
    Generate reference ranges for each measurement,
    separately within Pull, Recovery and Setup.
    """

    data = long_data.copy()

    data["phase_progress_bin"] = pd.cut(
        data["phase_progress"],
        bins=np.linspace(0, 1, bins + 1),
        labels=False,
        include_lowest=True,
    )

    # Average frames within each stroke and phase bin.
    stroke_means = (
        data.groupby(
            [
                "measurement",
                "stroke_phase",
                "paddler_id",
                "stroke_id",
                "phase_progress_bin",
            ],
            observed=True,
        )["value"]
        .mean()
        .reset_index()
    )

    # Average strokes within each paddler.
    paddler_means = (
        stroke_means.groupby(
            [
                "measurement",
                "stroke_phase",
                "paddler_id",
                "phase_progress_bin",
            ],
            observed=True,
        )["value"]
        .mean()
        .reset_index()
    )

    # Calculate reference distributions across paddlers.
    reference = (
        paddler_means.groupby(
            [
                "measurement",
                "stroke_phase",
                "phase_progress_bin",
            ],
            observed=True,
        )["value"]
        .agg(
            mean="mean",
            median="median",
            lower="min",
            upper="max",
            percentile_10=lambda x: x.quantile(0.10),
            percentile_90=lambda x: x.quantile(0.90),
            paddler_count="count",
        )
        .reset_index()
    )

    reference["phase_progress_percent"] = (
        (reference["phase_progress_bin"] + 0.5)
        / bins * 100
    )

    reference.to_csv(
        OUTPUT_DIR / "phase_reference_ranges.csv",
        index=False,
    )

    return reference

def main():
    warnings.filterwarnings("ignore", category=RuntimeWarning)

    # Create plot output folder.
    plot_dir = OUTPUT_DIR / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)

    print("Loading frame measurements...")
    frames = load_frame_data()

    print("Segmenting complete strokes...")
    strokes = segment_all_videos(frames)

    print(f"Complete strokes found: {len(strokes)}")

    print("Building long-format stroke dataset...")
    long_data = build_long_stroke_dataset(strokes)

    reference_ranges = generate_phase_reference_ranges(long_data)

    print(
        f"\nMeasurements: {long_data['measurement'].nunique()}\n"
        f"Paddlers: {long_data['paddler_id'].nunique()}\n"
        f"Strokes: {long_data['stroke_id'].nunique()}\n"
        f"Frame observations: {len(long_data)}"
    )

    print("\nFitting linear mixed-effects models...")

    results, fitted_models, model_datasets = fit_mixed_models(
        long_data
    )

    print("\nMixed model results:")
    print(
        results[
            [
                "measurement",
                "term",
                "coefficient",
                "p_value",
                "fdr_adjusted_p_value",
                "converged",
            ]
        ].to_string(index=False)
    )

    print("\nGenerating plots...")

    print("1/6: Individual stroke trajectories...")
    plot_individual_strokes(long_data, plot_dir)

    print("2/6: Average trajectories by paddler...")
    plot_paddler_averages(long_data, plot_dir)

    print("3/6: Mixed-model predicted curves...")
    plot_mixed_model_curves(fitted_models, plot_dir)

    print("4/6: Residuals versus fitted values...")
    plot_residuals_vs_fitted(
        fitted_models,
        model_datasets,
        plot_dir,
    )

    print("5/6: Residual Q-Q plots...")
    plot_residual_qq(
        fitted_models,
        model_datasets,
        plot_dir,
    )

    print("6/6: Residual autocorrelation...")
    plot_residual_autocorrelation(
        fitted_models,
        model_datasets,
        plot_dir,
    )

    print("\nFinished!")

    print(f"\nOutputs saved to: {OUTPUT_DIR}")
    print(f"Plots saved to: {plot_dir}")

    print("\nMain output files:")
    print("  detected_catches.csv")
    print("  stroke_frame_measurements_long.csv")
    print("  mixed_model_results.csv")
    print("  model_*.txt")
    print("  plots/")

if __name__ == "__main__":
    main()
