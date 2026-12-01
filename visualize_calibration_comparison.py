import argparse
import pathlib

import pandas as pd

from utils import ensure_dir

try:
    import matplotlib.pyplot as plt
except ImportError:  # pragma: no cover - optional visualization dependency
    plt = None


def get_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Visualize pre vs post calibration Wasserstein distances per question."
    )
    parser.add_argument(
        "--diagnostics_csv",
        type=pathlib.Path,
        default=pathlib.Path("opinionqa_ssr_plots/ssr_diagnostics.csv"),
        help="Path to ssr_diagnostics.csv.",
    )
    parser.add_argument(
        "--run_dir",
        type=pathlib.Path,
        default=None,
        help="Run directory containing metrics/ssr_diagnostics.csv.",
    )
    parser.add_argument(
        "--output_path",
        type=pathlib.Path,
        default=pathlib.Path("opinionqa_ssr_plots/pre_post_wasserstein.png"),
        help="Path to save the visualization image.",
    )
    parser.add_argument(
        "--include_calibration",
        action="store_true",
        help="Include calibration set questions in the plot.",
    )
    return parser.parse_args()


def main() -> None:
    args = get_args()
    if plt is None:
        raise RuntimeError("matplotlib is required for plotting.")

    diagnostics_csv = args.diagnostics_csv
    if args.run_dir is not None:
        diagnostics_csv = args.run_dir / "metrics" / "ssr_diagnostics.csv"
    df = pd.read_csv(diagnostics_csv)
    df = df.dropna(subset=["wasserstein_distance", "calibrated_wasserstein_distance"])
    if not args.include_calibration and "calibration_group" in df.columns:
        df = df[df["calibration_group"] != "calibration"]

    if df.empty:
        raise ValueError("No rows available after filtering.")

    df = df.copy()
    df["delta_wasserstein"] = df["wasserstein_distance"] - df["calibrated_wasserstein_distance"]
    df = df.sort_values("delta_wasserstein", ascending=False)

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.bar(range(len(df)), df["delta_wasserstein"], color="#2c7fb8")
    ax.axhline(0.0, color="black", linewidth=1)

    mean_delta = df["delta_wasserstein"].mean()
    median_delta = df["delta_wasserstein"].median()
    ax.set_xlabel("Questions (sorted by improvement)")
    ax.set_ylabel("Wasserstein improvement (pre - post)")
    ax.set_title(
        f"Calibration Improvement per Question (mean={mean_delta:.3f}, median={median_delta:.3f})"
    )
    ax.set_xticks([])
    fig.tight_layout()
    output_path = args.output_path
    if args.run_dir is not None:
        output_path = args.run_dir / "plots" / "summary" / "pre_post_wasserstein.png"
        ensure_dir(output_path.parent)
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
