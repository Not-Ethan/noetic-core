import argparse
import pathlib
import subprocess
import sys


def get_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run generation -> SSR -> summary plots for a single OpinionQA run."
    )
    parser.add_argument(
        "--generation_config",
        type=pathlib.Path,
        default=pathlib.Path("opinionqa_anchor_config.json"),
        help="Config for generation step.",
    )
    parser.add_argument(
        "--ssr_config",
        type=pathlib.Path,
        default=pathlib.Path("opinionqa_visualization_config.json"),
        help="Config for SSR evaluation step.",
    )
    parser.add_argument(
        "--run_dir",
        type=pathlib.Path,
        default=None,
        help="Optional run directory override for all steps.",
    )
    return parser.parse_args()


def _run_step(args: list[str]) -> None:
    subprocess.run(args, check=True)


def main() -> None:
    args = get_args()
    python_exe = sys.executable

    gen_cmd = [
        python_exe,
        "generate_llm_outputs_opinionqa_anchors.py",
        "--config",
        str(args.generation_config),
    ]
    ssr_cmd = [
        python_exe,
        "visualize_opinionqa_ssr.py",
        "--config",
        str(args.ssr_config),
    ]
    summary_cmd = [
        python_exe,
        "visualize_run_summary.py",
    ]

    if args.run_dir is not None:
        run_dir = str(args.run_dir)
        gen_cmd.extend(["--run_dir", run_dir])
        ssr_cmd.extend(["--run_dir", run_dir])
        summary_cmd.extend(["--run_dir", run_dir])

    _run_step(gen_cmd)
    _run_step(ssr_cmd)
    _run_step(summary_cmd)


if __name__ == "__main__":
    main()
