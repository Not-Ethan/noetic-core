import argparse
import json
import ast
import pathlib
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sentence_transformers import SentenceTransformer

from utils import ensure_dir, update_run_metadata, utc_timestamp, write_json

try:
    import matplotlib.pyplot as plt
except ImportError:  # pragma: no cover - optional visualization dependency
    plt = None

REPO_ROOT = pathlib.Path(__file__).resolve().parent


def _parse_list(value: str) -> List[float]:
    if isinstance(value, list):
        return value
    if isinstance(value, str):
        value = value.strip()
        if not value:
            return []
        try:
            return list(json.loads(value))
        except json.JSONDecodeError:
            return list(ast.literal_eval(value))
    return list(value)


def _js_divergence(p: np.ndarray, q: np.ndarray) -> float:
    eps = 1e-8
    p = np.clip(p, eps, 1.0)
    q = np.clip(q, eps, 1.0)
    p = p / p.sum()
    q = q / q.sum()
    m = 0.5 * (p + q)
    kl_pm = np.sum(p * np.log(p / m))
    kl_qm = np.sum(q * np.log(q / m))
    return float(0.5 * (kl_pm + kl_qm))


def _wasserstein_distance(p: np.ndarray, q: np.ndarray) -> float:
    p = p / p.sum()
    q = q / q.sum()
    cdf_p = np.cumsum(p)
    cdf_q = np.cumsum(q)
    return float(np.mean(np.abs(cdf_p - cdf_q)))


def _anchor_linear_norm(
    response_embeddings: torch.Tensor,
    anchor_embeddings: torch.Tensor,
    calibration_bias: float = 0.0,
    temperature: float = 1.0,
) -> np.ndarray:
    response_embeddings = response_embeddings.to(anchor_embeddings.device)
    sims = F.cosine_similarity(
        response_embeddings.unsqueeze(1),
        anchor_embeddings.unsqueeze(0),
        dim=-1,
    )

    if temperature != 1.0:
        sims = sims / temperature

    if calibration_bias != 0:
        sims[:, -2:] -= calibration_bias

    min_vals = sims.min(dim=-1, keepdim=True).values
    shifted = sims - min_vals
    row_sums = shifted.sum(dim=-1, keepdim=True) + 1e-9
    probs = shifted / row_sums
    return probs.mean(dim=0).detach().cpu().numpy()


def _avg_raw_spread(
    response_embeddings: torch.Tensor, anchor_embeddings: torch.Tensor
) -> float:
    response_norm = F.normalize(response_embeddings, dim=-1)
    anchors_norm = F.normalize(anchor_embeddings, dim=-1)
    sims = response_norm @ anchors_norm.t()
    spread = sims.max(dim=-1).values - sims.min(dim=-1).values
    return float(spread.mean().detach().cpu().item())


def _avg_raw_spread_from_sims(sims: torch.Tensor) -> float:
    spread = sims.max(dim=-1).values - sims.min(dim=-1).values
    return float(spread.mean().detach().cpu().item())


def _anchor_cloud_linear_norm(
    response_embeddings: torch.Tensor,
    anchor_clouds: List[torch.Tensor],
    calibration_bias: float = 0.0,
    temperature: float = 1.0,
) -> tuple[np.ndarray, float]:
    response_embeddings = response_embeddings.to(anchor_clouds[0].device)
    sims_per_score = []
    for cloud_embeddings in anchor_clouds:
        sims = F.cosine_similarity(
            response_embeddings.unsqueeze(1),
            cloud_embeddings.unsqueeze(0),
            dim=-1,
        )
        sims_per_score.append(sims.max(dim=-1).values)
    sims = torch.stack(sims_per_score, dim=-1)

    if temperature != 1.0:
        sims = sims / temperature

    if calibration_bias != 0:
        sims[:, -2:] -= calibration_bias

    min_vals = sims.min(dim=-1, keepdim=True).values
    shifted = sims - min_vals
    row_sums = shifted.sum(dim=-1, keepdim=True) + 1e-9
    probs = shifted / row_sums
    return probs.mean(dim=0).detach().cpu().numpy(), _avg_raw_spread_from_sims(sims)


def _mean_pairwise_js(dists: List[np.ndarray]) -> float:
    if len(dists) < 2:
        return float("nan")
    total = 0.0
    count = 0
    for i in range(len(dists)):
        for j in range(i + 1, len(dists)):
            total += _js_divergence(dists[i], dists[j])
            count += 1
    return total / count if count else float("nan")


def _expected_score(dist: np.ndarray) -> float:
    if dist.size == 0:
        return float("nan")
    scores = np.arange(1, len(dist) + 1, dtype=float)
    return float(np.sum(scores * dist))


def _shift_distribution(dist: np.ndarray, delta: float) -> np.ndarray:
    if dist.size == 0 or abs(delta) < 1e-9:
        return dist.copy()
    n = len(dist)
    shifted = np.zeros_like(dist, dtype=float)
    for idx, prob in enumerate(dist):
        if prob == 0:
            continue
        target = idx + delta
        if target <= 0:
            shifted[0] += prob
            continue
        if target >= n - 1:
            shifted[-1] += prob
            continue
        lower = int(np.floor(target))
        upper = int(np.ceil(target))
        if lower == upper:
            shifted[lower] += prob
        else:
            weight_upper = target - lower
            weight_lower = 1.0 - weight_upper
            shifted[lower] += prob * weight_lower
            shifted[upper] += prob * weight_upper
    total = shifted.sum()
    if total > 0:
        shifted = shifted / total
    return shifted


def get_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Visualize SSR (semantic anchor) performance per question."
    )
    parser.add_argument(
        "--config",
        type=pathlib.Path,
        default=REPO_ROOT / "opinionqa_visualization_config.json",
        help="Path to JSON config for repeatable runs.",
    )
    parser.add_argument(
        "--run_dir",
        type=pathlib.Path,
        default=None,
        help="Optional run directory override for outputs and metadata.",
    )
    return parser.parse_args()


def _load_config(config_path: pathlib.Path) -> Dict[str, Any]:
    with config_path.open("r", encoding="utf-8") as f:
        payload = json.load(f)
    required = [
        "survey_csv",
        "limit",
        "include_overall_only",
        "anchor_temperature",
        "embed_model_name",
    ]
    missing = [key for key in required if key not in payload]
    if missing:
        raise ValueError(f"Config missing required keys: {missing}")
    if not payload.get("input_csv") and not payload.get("run_dir"):
        raise ValueError("Config must include input_csv or run_dir.")
    return payload


def main() -> None:
    args = get_args()
    if plt is None:
        raise RuntimeError("matplotlib is required for plotting.")

    config = _load_config(args.config)
    run_dir = pathlib.Path(args.run_dir) if args.run_dir else None
    if run_dir is None and config.get("run_dir"):
        run_dir = pathlib.Path(config["run_dir"])
    if run_dir is not None:
        ensure_dir(run_dir)
        write_json(run_dir / "config" / "ssr.json", config)
        update_run_metadata(
            run_dir,
            {
                "run_dir": str(run_dir),
                "ssr_started_at": utc_timestamp(),
            },
        )

    input_csv = pathlib.Path(config["input_csv"]) if config.get("input_csv") else None
    if input_csv is None and run_dir is not None:
        input_csv = run_dir / "generation" / "llm_outputs.csv"
    if input_csv is None:
        raise ValueError("input_csv must be provided when run_dir is not set.")
    survey_csv = pathlib.Path(config["survey_csv"])
    output_dir = pathlib.Path(config["output_dir"]) if config.get("output_dir") else None
    if output_dir is None and run_dir is not None:
        output_dir = run_dir / "plots" / "per_question"
    if output_dir is None:
        output_dir = pathlib.Path("opinionqa_ssr_plots")
    limit = int(config["limit"])
    include_overall_only = bool(config["include_overall_only"])
    anchor_temperature = float(config["anchor_temperature"])
    calibration_bias = float(config.get("calibration_bias", 0.0))
    embed_model_name = config["embed_model_name"]
    if anchor_temperature <= 0:
        raise ValueError("anchor_temperature must be > 0.")
    update_run_metadata(
        run_dir,
        {
            "ssr_input_csv": str(input_csv),
            "anchor_temperature": anchor_temperature,
            "embed_model_name": embed_model_name,
        },
    )
    metrics_csv = config.get("metrics_csv")
    if metrics_csv:
        metrics_path = pathlib.Path(metrics_csv)
    elif run_dir is not None:
        metrics_path = run_dir / "metrics" / "ssr_metrics.csv"
    else:
        metrics_path = pathlib.Path("opinionqa_ssr_metrics.csv")
    diagnostics_path = pathlib.Path(
        config.get(
            "diagnostics_csv",
            (run_dir / "metrics" / "ssr_diagnostics.csv") if run_dir is not None else output_dir / "ssr_diagnostics.csv",
        )
    )
    calibration_qkeys_path = config.get("calibration_qkeys_path")
    calibration_qkeys_list = config.get("calibration_qkeys", [])
    calibration_fraction = float(config.get("calibration_fraction", 0.0))
    calibration_seed = int(config.get("calibration_seed", 42))
    anchors_path = pathlib.Path(
        config.get(
            "anchors_path",
            REPO_ROOT / "data/opinionqa/processed/ordinal_type_anchors.json",
        )
    )
    labeled_path = pathlib.Path(
        config.get(
            "labeled_qkey_path",
            REPO_ROOT / "data/opinionqa/processed/refined_qkey_dict_labeled.json",
        )
    )

    df = pd.read_csv(input_csv)
    if include_overall_only:
        df = df[df["attribute"].str.lower() == "overall"].copy()

    survey_df = pd.read_csv(survey_csv)
    survey_df["responses"] = survey_df["responses"].apply(_parse_list)
    survey_df["options"] = survey_df["options"].apply(_parse_list)
    survey_df = survey_df[
        survey_df["attribute"].str.lower().eq("overall")
        & survey_df["group"].str.lower().eq("overall")
    ]
    survey_df = survey_df.drop_duplicates(subset=["qkey"]).set_index("qkey")

    embedder = SentenceTransformer(embed_model_name)
    anchor_payload = json.loads(anchors_path.read_text(encoding="utf-8"))
    anchors_by_type = anchor_payload.get("anchors", {})
    anchor_clouds_by_type = anchor_payload.get("anchor_clouds", {})
    labeled_payload = json.loads(labeled_path.read_text(encoding="utf-8"))
    labeled_by_qkey = {
        qkey: meta for qkey, meta in labeled_payload.items() if isinstance(meta, dict)
    }
    anchor_cache: Dict[tuple, torch.Tensor] = {}
    cloud_cache: Dict[tuple, List[torch.Tensor]] = {}

    ensure_dir(output_dir)
    if metrics_path is not None:
        ensure_dir(metrics_path.parent)
    if diagnostics_path is not None:
        ensure_dir(diagnostics_path.parent)

    qkeys = df["qkey"].dropna().unique().tolist()
    if limit and limit > 0:
        qkeys = qkeys[: limit]

    calibration_qkeys = set()
    if not calibration_qkeys_path and run_dir is not None:
        default_split = run_dir / "splits" / "calibration_qkeys.txt"
        if default_split.exists():
            calibration_qkeys_path = str(default_split)

    if calibration_qkeys_path:
        calib_path = pathlib.Path(calibration_qkeys_path)
        calibration_qkeys = {
            str(qkey).strip()
            for qkey in calib_path.read_text(encoding="utf-8").splitlines()
            if str(qkey).strip()
        }
    elif calibration_qkeys_list:
        calibration_qkeys = {str(qkey).strip() for qkey in calibration_qkeys_list}
    elif calibration_fraction > 0:
        rng = np.random.default_rng(calibration_seed)
        sample_size = max(1, int(round(len(qkeys) * calibration_fraction)))
        calibration_qkeys = set(rng.choice(qkeys, size=sample_size, replace=False).tolist())
        if run_dir is not None:
            split_path = run_dir / "splits" / "calibration_qkeys.txt"
            ensure_dir(split_path.parent)
            split_path.write_text("\n".join(sorted(calibration_qkeys)) + "\n", encoding="utf-8")
            update_run_metadata(
                run_dir,
                {
                    "calibration_seed": calibration_seed,
                    "calibration_fraction": calibration_fraction,
                    "calibration_qkeys_path": str(split_path),
                },
            )

    metrics_rows = []
    per_qkey_records = []
    for qkey in qkeys:
        subset = df[df["qkey"] == qkey]
        if subset.empty:
            continue
        if qkey not in survey_df.index:
            continue

        survey_row = survey_df.loc[qkey]
        options = [opt for opt in survey_row["options"] if str(opt).strip().lower() != "refused"]
        true_dist = np.array(survey_row["responses"], dtype=float)
        question = survey_row.get("question", qkey)

        response_texts = subset["llm_response"].dropna().astype(str).tolist()
        if not response_texts:
            continue
        response_uniqueness_ratio = len(set(response_texts)) / len(response_texts)

        response_embeddings = embedder.encode(
            response_texts, convert_to_tensor=True, normalize_embeddings=False
        )
        anchors_sets = None
        anchors_cloud = None
        label_meta = labeled_by_qkey.get(qkey)
        if label_meta and label_meta.get("measurement") == "ordinal":
            ordinal_type = label_meta.get("ordinal_type")
            if ordinal_type in anchor_clouds_by_type:
                anchors_for_type = anchor_clouds_by_type[ordinal_type]
                anchors_cloud = anchors_for_type.get(str(len(options)))
            if ordinal_type in anchors_by_type:
                anchors_for_type = anchors_by_type[ordinal_type]
                anchors_sets = anchors_for_type.get(str(len(options)))

        used_generic_anchors = bool(anchors_sets)
        avg_raw_spread = float("nan")
        anchor_set_divergence = float("nan")
        if anchors_cloud:
            cache_key = (ordinal_type, len(options))
            cloud_embeddings = cloud_cache.get(cache_key)
            if cloud_embeddings is None:
                cloud_embeddings = []
                for cloud in anchors_cloud:
                    cloud_embeddings.append(
                        embedder.encode(
                            cloud, convert_to_tensor=True, normalize_embeddings=False
                        )
                    )
                cloud_cache[cache_key] = cloud_embeddings
            pred_dist, avg_raw_spread = _anchor_cloud_linear_norm(
                response_embeddings,
                cloud_embeddings,
                calibration_bias=calibration_bias,
                temperature=anchor_temperature,
            )
            used_generic_anchors = True
        elif anchors_sets:
            pred_dists = []
            spreads = []
            for idx, anchor_set in enumerate(anchors_sets):
                cache_key = (ordinal_type, len(options), idx)
                anchor_embeddings = anchor_cache.get(cache_key)
                if anchor_embeddings is None:
                    anchor_embeddings = embedder.encode(
                        anchor_set, convert_to_tensor=True, normalize_embeddings=False
                    )
                    anchor_cache[cache_key] = anchor_embeddings
                spreads.append(_avg_raw_spread(response_embeddings, anchor_embeddings))
                pred_dists.append(
                    _anchor_linear_norm(
                        response_embeddings,
                        anchor_embeddings,
                        calibration_bias=calibration_bias,
                        temperature=anchor_temperature,
                    )
                )
            pred_dist = np.mean(np.stack(pred_dists, axis=0), axis=0)
            avg_raw_spread = float(np.mean(spreads)) if spreads else float("nan")
            anchor_set_divergence = _mean_pairwise_js(pred_dists)
        else:
            anchor_embeddings = embedder.encode(
                options, convert_to_tensor=True, normalize_embeddings=False
            )
            pred_dist = _anchor_linear_norm(
                response_embeddings,
                anchor_embeddings,
                calibration_bias=calibration_bias,
                temperature=anchor_temperature,
            )
            avg_raw_spread = _avg_raw_spread(response_embeddings, anchor_embeddings)

        if len(true_dist) != len(pred_dist) or len(true_dist) != len(options):
            continue

        js = _js_divergence(pred_dist, true_dist)
        wasserstein = _wasserstein_distance(pred_dist, true_dist)
        ordinal_type = label_meta.get("ordinal_type") if label_meta else None
        per_qkey_records.append(
            {
                "qkey": qkey,
                "question": question,
                "ordinal_type": ordinal_type,
                "num_options": len(options),
                "true_dist": true_dist,
                "pred_dist": pred_dist,
                "js_divergence": js,
                "wasserstein_distance": wasserstein,
                "num_responses": len(response_texts),
                "avg_raw_spread": avg_raw_spread,
                "anchor_set_divergence": anchor_set_divergence,
                "response_uniqueness_ratio": response_uniqueness_ratio,
                "used_generic_anchors": used_generic_anchors,
            }
        )

        fig, ax = plt.subplots(figsize=(8, 4))
        x = list(range(len(options)))
        width = 0.38
        ax.bar([i - width / 2 for i in x], true_dist, width=width, label="Human")
        ax.bar([i + width / 2 for i in x], pred_dist, width=width, label="LLM (SSR)")
        ax.set_xticks(x)
        ax.set_xticklabels(options, rotation=30, ha="right")
        ax.set_ylabel("Probability")
        ax.set_title(f"{qkey}: {question}")
        ax.set_ylim(0, max(max(true_dist), max(pred_dist)) * 1.2)
        ax.legend()
        fig.tight_layout()
        out_path = output_dir / f"{qkey}.png"
        fig.savefig(out_path, dpi=200)
        plt.close(fig)

    calibration_biases: Dict[tuple, float] = {}
    if calibration_qkeys:
        grouped: Dict[tuple, List[float]] = {}
        for record in per_qkey_records:
            if record["qkey"] not in calibration_qkeys:
                continue
            key = (record["ordinal_type"], record["num_options"])
            if key[0] is None:
                continue
            mean_human = _expected_score(record["true_dist"])
            mean_llm = _expected_score(record["pred_dist"])
            grouped.setdefault(key, []).append(mean_human - mean_llm)
        for key, values in grouped.items():
            if values:
                calibration_biases[key] = float(np.mean(values))

    for record in per_qkey_records:
        key = (record["ordinal_type"], record["num_options"])
        mean_human = _expected_score(record["true_dist"])
        mean_llm = _expected_score(record["pred_dist"])
        bias_value = calibration_biases.get(key)
        is_calibration = record["qkey"] in calibration_qkeys if calibration_qkeys else False
        calibrated_pred_dist = None
        calibrated_js = float("nan")
        calibrated_wasserstein = float("nan")
        calibrated_mean_llm = float("nan")
        bias_applied = False

        if not is_calibration and bias_value is not None:
            calibrated_pred_dist = _shift_distribution(record["pred_dist"], bias_value)
            calibrated_js = _js_divergence(calibrated_pred_dist, record["true_dist"])
            calibrated_wasserstein = _wasserstein_distance(calibrated_pred_dist, record["true_dist"])
            calibrated_mean_llm = _expected_score(calibrated_pred_dist)
            bias_applied = True

        metrics_rows.append(
            {
                "qkey": record["qkey"],
                "ordinal_type": record["ordinal_type"],
                "num_options": record["num_options"],
                "js_divergence": record["js_divergence"],
                "wasserstein_distance": record["wasserstein_distance"],
                "num_responses": record["num_responses"],
                "avg_raw_spread": record["avg_raw_spread"],
                "anchor_set_divergence": record["anchor_set_divergence"],
                "response_uniqueness_ratio": record["response_uniqueness_ratio"],
                "used_generic_anchors": record["used_generic_anchors"],
                "mean_human": mean_human,
                "mean_llm": mean_llm,
                "calibration_group": "calibration" if is_calibration else "evaluation",
                "bias_value": bias_value,
                "bias_applied": bias_applied,
                "calibrated_js_divergence": calibrated_js,
                "calibrated_wasserstein_distance": calibrated_wasserstein,
                "calibrated_mean_llm": calibrated_mean_llm,
            }
        )

    if metrics_rows:
        metrics_df = pd.DataFrame(metrics_rows)
        if metrics_path:
            metrics_df.to_csv(metrics_path, index=False)
        if diagnostics_path:
            metrics_df.to_csv(diagnostics_path, index=False)
        update_run_metadata(
            run_dir,
            {
                "ssr_completed_at": utc_timestamp(),
                "metrics_path": str(metrics_path) if metrics_path else None,
                "diagnostics_path": str(diagnostics_path) if diagnostics_path else None,
                "num_qkeys_evaluated": int(metrics_df["qkey"].nunique()),
            },
        )


if __name__ == "__main__":
    main()
