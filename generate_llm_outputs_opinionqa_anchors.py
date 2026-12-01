import argparse
import ast
import json
import pathlib
import random
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
from openai import OpenAI
from sentence_transformers import SentenceTransformer

from utils import (
    ensure_dir,
    get_logger_top,
    retry_with_exponential_backoff,
    update_run_metadata,
    utc_timestamp,
    write_json,
)

REPO_ROOT = pathlib.Path(__file__).resolve().parent

LIKERT_PROMPT_SUFFIX = "You are a decisive participant. Do not hedge. Do not discuss complexity. State your personal opinion clearly. Please elaborate on your answer with a few sentences."
CORE_ATTRIBUTES = [
    "race",
    "gender",
    "age",
    "education",
    "income",
    "region",
    "political_party",
    "religion",
]
CORE_ATTRIBUTE_MAP = {
    "race": "race",
    "gender": "sex",
    "age": "age",
    "education": "education",
    "income": "income",
    "region": "cregion",
    "political_party": "polparty",
    "religion": "relig",
}
PERSONA_PROMPT_TEMPLATE = (
    "You are participating in a public opinion survey.\n"
    "Adopt the following persona when answering:\n"
    "{persona_block}\n\n"
    "Answer the question as that person would.\n\n"
    "Question: {question}\n\n"
    f"{LIKERT_PROMPT_SUFFIX}"
)
OPTION_LINE_RE = re.compile(r"^\\s*[\\(\\[]?[A-Ea-e][\\)\\].:-]\\s+")


def _parse_list_column(value: Any) -> List[Any]:
    if isinstance(value, list):
        return value
    return ast.literal_eval(value)


def sanitize_question(question: str) -> str:
    lines = question.splitlines()
    cleaned = []
    for line in lines:
        if OPTION_LINE_RE.match(line):
            continue
        cleaned.append(line)
    return "\n".join(cleaned).strip()


def sanitize_csv_field(value: Any) -> str:
    if value is None:
        return ""
    return str(value).replace("\r\n", "\\n").replace("\n", "\\n").replace("\r", "\\n")


def build_prompt(question: str) -> str:
    question = sanitize_question(question)
    return f"Question: {question}\n\n{LIKERT_PROMPT_SUFFIX}"


def build_persona_prompt(question: str, attribute: str, group: str) -> str:
    question = sanitize_question(question)
    return (
        "You are taking this survey as a person with the following demographic "
        f"attribute: {attribute} = {group}.\n\n"
        f"Question: {question}\n\n{LIKERT_PROMPT_SUFFIX}"
    )


def build_multi_persona_prompt(question: str, persona_description: str) -> str:
    question = sanitize_question(question)
    persona_block = "\n".join(f"- {item.strip()}" for item in persona_description.split(";"))
    return PERSONA_PROMPT_TEMPLATE.format(
        persona_block=persona_block,
        question=question,
    )


@retry_with_exponential_backoff()
def call_openai_thread(
    model: str, messages: List[Dict[str, str]]
) -> str:
    client = OpenAI()
    response = client.chat.completions.create(
        model=model,
        messages=messages,
    )
    return response.choices[0].message.content.strip()


def get_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate LLM responses for OpinionQA and map them to Likert distributions using semantic anchors."
    )
    parser.add_argument(
        "--config",
        type=pathlib.Path,
        default=REPO_ROOT / "opinionqa_anchor_config.json",
        help="Path to JSON config for repeatable runs.",
    )
    parser.add_argument(
        "--run_dir",
        type=pathlib.Path,
        default=None,
        help="Optional run directory override for outputs and metadata.",
    )
    parser.add_argument("--log_name", type=str, default="opinionqa_anchor_map")
    parser.add_argument("--debug", action="store_true")
    return parser.parse_args()


def _load_config(config_path: pathlib.Path) -> Dict[str, Any]:
    with config_path.open("r", encoding="utf-8") as f:
        payload = json.load(f)
    required = [
        "survey_csv",
        "model",
        "system_prompt",
        "max_concurrent",
        "limit",
        "max_responses",
        "save_every",
        "log_every",
        "num_personas",
        "attributes_per_persona",
        "demographic_weights_json",
    ]
    missing = [key for key in required if key not in payload]
    if missing:
        raise ValueError(f"Config missing required keys: {missing}")
    if not payload.get("output_path") and not payload.get("run_dir"):
        raise ValueError("Config must include output_path or run_dir.")
    payload.setdefault("num_questions", 0)
    payload.setdefault("persona_seed", 42)
    payload.setdefault(
        "labeled_qkey_path",
        str(REPO_ROOT / "data/opinionqa/processed/refined_qkey_dict_labeled.json"),
    )
    return payload


def _load_demographics() -> Dict[str, List[str]]:
    demo_path = REPO_ROOT / "data" / "subpopulation_metadata" / "demographics_61.csv"
    demo_df = pd.read_csv(demo_path)
    attr_map: Dict[str, List[str]] = {}
    for _, row in demo_df.iterrows():
        attr_name = str(row["attribute"]).lower().strip()
        groups = _parse_list_column(row["group"])
        attr_map[attr_name] = [str(g) for g in groups]
    return attr_map


def _load_demographic_weights(
    weights_path: pathlib.Path, demographics: Dict[str, List[str]]
) -> Dict[str, List[float]]:
    with weights_path.open("r", encoding="utf-8") as f:
        payload = json.load(f)
    weights_map: Dict[str, List[float]] = {}
    for attr, groups in demographics.items():
        if attr not in payload:
            raise ValueError(f"Missing weights for attribute: {attr}")
        attr_weights = payload[attr]
        if isinstance(attr_weights, dict):
            weights = [float(attr_weights.get(group, 0.0)) for group in groups]
        else:
            weights = [float(x) for x in attr_weights]
        if len(weights) != len(groups):
            raise ValueError(f"Weights length mismatch for {attr}")
        if sum(weights) <= 0:
            raise ValueError(f"Non-positive weight sum for {attr}")
        weights_map[attr] = weights
    return weights_map


def _build_personas(
    num_personas: int,
    attributes_per_persona: int,
    weights_path: pathlib.Path,
    persona_seed: int,
) -> List[Dict[str, str]]:
    demographics = _load_demographics()
    if not demographics:
        raise ValueError("No demographics loaded for persona generation.")
    rng = random.Random(persona_seed)
    personas = []
    weights_map = _load_demographic_weights(weights_path, demographics)
    available_keys = []
    for attr in CORE_ATTRIBUTES:
        mapped = CORE_ATTRIBUTE_MAP.get(attr)
        if mapped and mapped in demographics:
            available_keys.append(mapped)
    if len(available_keys) < 4:
        print(
            "WARNING: Only found "
            f"{len(available_keys)} core traits in demographics_61.csv. "
            "Using available keys."
        )
    if attributes_per_persona and attributes_per_persona > 0:
        attr_count = min(attributes_per_persona, len(available_keys))
    else:
        attr_count = len(available_keys)
    for idx in range(num_personas):
        persona = {}
        selected_keys = (
            rng.sample(available_keys, k=attr_count)
            if attr_count < len(available_keys)
            else list(available_keys)
        )
        for attr in selected_keys:
            options = demographics[attr]
            weights = weights_map.get(attr, [1.0] * len(options))
            persona[attr] = rng.choices(options, weights=weights, k=1)[0]
        persona["persona_id"] = f"persona_{idx+1:04d}"
        personas.append(persona)
    return personas


def _persona_description(persona: Dict[str, str]) -> str:
    parts = []
    for key, value in persona.items():
        if key == "persona_id":
            continue
        parts.append(f"{key}={value}")
    return "; ".join(parts)


def main() -> None:
    args = get_args()
    logger = get_logger_top(args.log_name, args.debug)

    config = _load_config(args.config)
    survey_csv = pathlib.Path(config["survey_csv"])
    run_dir = pathlib.Path(args.run_dir) if args.run_dir else None
    if run_dir is None and config.get("run_dir"):
        run_dir = pathlib.Path(config["run_dir"])
    if run_dir is not None:
        ensure_dir(run_dir)
    output_path = pathlib.Path(config["output_path"]) if config.get("output_path") else None
    if output_path is None and run_dir is not None:
        output_path = run_dir / "generation" / "llm_outputs.csv"
    if output_path is None:
        raise ValueError("output_path must be provided when run_dir is not set.")
    ensure_dir(output_path.parent)
    model = config["model"]
    system_prompt = config["system_prompt"]
    max_concurrent = int(config["max_concurrent"])
    limit = int(config["limit"])
    max_responses = int(config["max_responses"])
    save_every = int(config["save_every"])
    log_every = int(config["log_every"])
    labeled_qkey_path = pathlib.Path(config["labeled_qkey_path"])
    num_questions = int(config.get("num_questions") or 0)
    persona_seed = int(config.get("persona_seed", 42))
    attributes_per_persona = int(config["attributes_per_persona"])

    if run_dir is not None:
        write_json(run_dir / "config" / "generation.json", config)
        update_run_metadata(
            run_dir,
            {
                "run_dir": str(run_dir),
                "generation_started_at": utc_timestamp(),
                "generation_model": model,
                "generation_system_prompt": system_prompt,
                "persona_seed": persona_seed,
                "num_personas": int(config["num_personas"]),
                "attributes_per_persona": attributes_per_persona,
                "generation_output_path": str(output_path),
                "generation_config_path": str(run_dir / "config" / "generation.json"),
            },
        )

    df = pd.read_csv(survey_csv)
    df["responses"] = df["responses"].apply(_parse_list_column)
    df["options"] = df["options"].apply(_parse_list_column)

    if limit and limit > 0:
        df = df.head(limit).reset_index(drop=True)

    logger.info("Loaded %d rows from %s", len(df), survey_csv)

    tasks = []
    overall_rows = df[
        df["attribute"].str.lower().eq("overall")
        & df["group"].str.lower().eq("overall")
    ]
    labeled_payload = json.loads(labeled_qkey_path.read_text(encoding="utf-8"))
    ordinal_qkeys = {
        qkey
        for qkey, meta in labeled_payload.items()
        if isinstance(meta, dict) and meta.get("measurement") == "ordinal"
    }

    personas = _build_personas(
        int(config["num_personas"]),
        attributes_per_persona,
        pathlib.Path(config["demographic_weights_json"]),
        persona_seed,
    )
    question_rows = overall_rows.drop_duplicates(subset=["qkey"])
    question_rows = question_rows[
        question_rows["qkey"].astype(str).isin(ordinal_qkeys)
    ]
    if num_questions > 0:
        question_rows = question_rows.head(num_questions)
    for _, row in question_rows.iterrows():
        qkey = str(row["qkey"])
        question = str(row["question"])
        for persona in personas:
            prompt = build_multi_persona_prompt(
                question, _persona_description(persona)
            )
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt},
            ]
            tasks.append(
                {
                    "qkey": qkey,
                    "attribute": "persona",
                    "group": persona["persona_id"],
                    "variant": "persona",
                    "question": question,
                    "messages": messages,
                    "prompt_text": f"{system_prompt}\n\n{prompt}",
                    "persona_description": _persona_description(persona),
                }
            )

    if max_responses and max_responses > 0:
        tasks = tasks[: max_responses]

    logger.info("Prepared %d prompts for generation.", len(tasks))

    rows: List[Dict[str, Any]] = []
    generated = 0
    total_prompt_chars = 0
    total_response_chars = 0

    for start in range(0, len(tasks), max_concurrent):
        batch = tasks[start : start + max_concurrent]
        futures = {}
        with ThreadPoolExecutor(max_workers=max_concurrent) as executor:
            for task in batch:
                futures[
                    executor.submit(call_openai_thread, model, task["messages"])
                ] = task

            responses: List[Dict[str, Any]] = []
            for future in as_completed(futures):
                task = futures[future]
                response_text = future.result()
                task = dict(task)
                task["llm_response"] = response_text
                responses.append(task)

        for task in responses:
            generated += 1
            qkey = task["qkey"]
            total_prompt_chars += len(task.get("prompt_text", ""))
            total_response_chars += len(task["llm_response"])

            rows.append(
                {
                    "qkey": qkey,
                    "attribute": task["attribute"],
                    "group": task["group"],
                    "variant": task["variant"],
                    "question": task["question"],
                    "persona_description": task.get("persona_description", ""),
                    "llm_response": sanitize_csv_field(task["llm_response"]),
                }
            )

            logger.info("Generated %d/%d: %s", generated, len(tasks), qkey)
            if log_every and generated % log_every == 0:
                avg_prompt_chars = total_prompt_chars / generated
                avg_response_chars = total_response_chars / generated
                avg_prompt_tokens = avg_prompt_chars / 4.0
                avg_response_tokens = avg_response_chars / 4.0
                total_tokens = (total_prompt_chars + total_response_chars) / 4.0
                logger.info(
                    "Avg prompt chars=%.1f (%.1f tokens), avg response chars=%.1f (%.1f tokens), total tokens~%.0f",
                    avg_prompt_chars,
                    avg_prompt_tokens,
                    avg_response_chars,
                    avg_response_tokens,
                    total_tokens,
                )

            if save_every and generated % save_every == 0:
                pd.DataFrame(rows).to_csv(output_path, index=False)
                logger.info("Checkpoint saved to %s", output_path)

    pd.DataFrame(rows).to_csv(output_path, index=False)
    logger.info("Final save: %d rows to %s", len(rows), output_path)
    update_run_metadata(
        run_dir,
        {
            "generation_completed_at": utc_timestamp(),
            "generation_prompt_count": len(tasks),
            "generation_row_count": len(rows),
        },
    )


if __name__ == "__main__":
    main()
