import argparse
import pathlib

import numpy as np
import pandas as pd

from utils import ensure_dir

try:
    import matplotlib.pyplot as plt
except ImportError:  # pragma: no cover - optional visualization dependency
    plt = None


def get_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Standard summary visualizations for an SSR run."
    )
    parser.add_argument(
        "--run_dir",
        type=pathlib.Path,
        default=None,
        help="Run directory containing metrics/ssr_diagnostics.csv.",
    )
    parser.add_argument(
        "--diagnostics_csv",
        type=pathlib.Path,
        default=None,
        help="Path to ssr_diagnostics.csv (overrides run_dir).",
    )
    parser.add_argument(
        "--output_dir",
        type=pathlib.Path,
        default=None,
        help="Directory to save plots (defaults to run_dir/plots/summary).",
    )
    return parser.parse_args()


def _resolve_paths(args: argparse.Namespace) -> tuple[pathlib.Path, pathlib.Path]:
    if args.diagnostics_csv:
        diagnostics_csv = args.diagnostics_csv
    elif args.run_dir:
        diagnostics_csv = args.run_dir / "metrics" / "ssr_diagnostics.csv"
    else:
        diagnostics_csv = pathlib.Path("opinionqa_ssr_plots/ssr_diagnostics.csv")

    if args.output_dir:
        output_dir = args.output_dir
    elif args.run_dir:
        output_dir = args.run_dir / "plots" / "summary"
    else:
        output_dir = pathlib.Path("opinionqa_ssr_plots")
    return diagnostics_csv, output_dir


def _evaluation_only(df: pd.DataFrame) -> pd.DataFrame:
    if "calibration_group" not in df.columns:
        return df
    return df[df["calibration_group"] != "calibration"].copy()


def _plot_hist(ax, data: pd.Series, label: str, color: str) -> None:
    ax.hist(data.dropna().to_numpy(), bins=30, alpha=0.7, label=label, color=color)
    ax.set_ylabel("Count")


def main() -> None:
    args = get_args()
    if plt is None:
        raise RuntimeError("matplotlib is required for plotting.")

    diagnostics_csv, output_dir = _resolve_paths(args)
    ensure_dir(output_dir)

    df = pd.read_csv(diagnostics_csv)
    eval_df = _evaluation_only(df)

    if eval_df.empty:
        raise ValueError("No evaluation rows available for plotting.")

    fig, ax = plt.subplots(figsize=(8, 5))
    _plot_hist(ax, eval_df["wasserstein_distance"], "Pre calibration", "#9ecae1")
    if "calibrated_wasserstein_distance" in eval_df.columns:
        _plot_hist(
            ax,
            eval_df["calibrated_wasserstein_distance"],
            "Post calibration",
            "#2ca25f",
        )
    ax.set_xlabel("Wasserstein distance (lower is better)")
    ax.set_title("Alignment Error Distribution")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(output_dir / "wasserstein_hist.png", dpi=200)
    plt.close(fig)

    if "calibrated_wasserstein_distance" in eval_df.columns:
        delta = eval_df["wasserstein_distance"] - eval_df["calibrated_wasserstein_distance"]
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.hist(delta.dropna().to_numpy(), bins=30, color="#2c7fb8", edgecolor="white")
        ax.axvline(0.0, color="black", linewidth=1)
        ax.set_xlabel("Wasserstein improvement (pre - post)")
        ax.set_ylabel("Count")
        ax.set_title("Calibration Improvement Distribution")
        fig.tight_layout()
        fig.savefig(output_dir / "wasserstein_improvement_hist.png", dpi=200)
        plt.close(fig)

    if {"mean_human", "mean_llm"}.issubset(eval_df.columns):
        fig, ax = plt.subplots(figsize=(6, 6))
        ax.scatter(
            eval_df["mean_human"],
            eval_df["mean_llm"],
            s=18,
            color="#3182bd",
            alpha=0.6,
            label="Pre calibration",
        )
        if "calibrated_mean_llm" in eval_df.columns:
            ax.scatter(
                eval_df["mean_human"],
                eval_df["calibrated_mean_llm"],
                s=18,
                color="#2ca25f",
                alpha=0.6,
                label="Post calibration",
            )
        min_val = float(np.nanmin(eval_df["mean_human"]))
        max_val = float(np.nanmax(eval_df["mean_human"]))
        ax.plot([min_val, max_val], [min_val, max_val], color="black", linewidth=1)
        ax.set_xlabel("Mean human score")
        ax.set_ylabel("Mean model score")
        ax.set_title("Mean Score Alignment")
        ax.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(output_dir / "mean_alignment_scatter.png", dpi=200)
        plt.close(fig)

    if {"num_options", "wasserstein_distance"}.issubset(eval_df.columns):
        fig, ax = plt.subplots(figsize=(8, 5))
        grouped = eval_df.groupby("num_options")["wasserstein_distance"]
        labels = [str(x) for x in grouped.groups.keys()]
        data = [grouped.get_group(k).dropna().to_numpy() for k in grouped.groups.keys()]
        ax.boxplot(data, labels=labels, showfliers=False)
        ax.set_xlabel("Number of options")
        ax.set_ylabel("Wasserstein distance")
        ax.set_title("Error by Number of Options")
        fig.tight_layout()
        fig.savefig(output_dir / "error_by_num_options.png", dpi=200)
        plt.close(fig)

    if {"response_uniqueness_ratio", "wasserstein_distance"}.issubset(eval_df.columns):
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.scatter(
            eval_df["response_uniqueness_ratio"],
            eval_df["wasserstein_distance"],
            s=18,
            color="#636363",
            alpha=0.6,
        )
        ax.set_xlabel("Response uniqueness ratio")
        ax.set_ylabel("Wasserstein distance")
        ax.set_title("Response Diversity vs Error")
        fig.tight_layout()
        fig.savefig(output_dir / "diversity_vs_error.png", dpi=200)
        plt.close(fig)


if __name__ == "__main__":
    main()
