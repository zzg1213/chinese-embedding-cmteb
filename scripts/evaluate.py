from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import mteb
from sentence_transformers import SentenceTransformer

from utils import ensure_dir, load_config, print_runtime, write_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate the trained model on selected C-MTEB tasks.")
    parser.add_argument("--config", default="configs/default.yaml", help="Path to the YAML config.")
    parser.add_argument("--model-dir", default=None, help="Model directory. Defaults to model.output_dir/final.")
    parser.add_argument("--output-dir", default=None, help="Directory for MTEB result files.")
    parser.add_argument("--tasks", nargs="*", default=None, help="MTEB task names.")
    parser.add_argument("--batch-size", type=int, default=None, help="Encoding batch size.")
    return parser.parse_args()


def resolve_tasks(task_names: list[str]) -> list[Any]:
    try:
        return mteb.get_tasks(tasks=task_names)
    except TypeError:
        return mteb.get_tasks(task_names)


def run_mteb(model: SentenceTransformer, tasks: list[Any], output_dir: Path, batch_size: int) -> None:
    try:
        evaluator = mteb.MTEB(tasks=tasks)
    except TypeError:
        evaluator = mteb.MTEB(tasks)

    evaluator.run(
        model,
        output_folder=str(output_dir),
        batch_size=batch_size,
        overwrite_results=True,
    )


def first_score(scores: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    preferred = ("test", "validation", "dev")
    for split in preferred:
        if split in scores:
            value = scores[split]
            if isinstance(value, list) and value:
                return split, value[0]
            if isinstance(value, dict):
                return split, value
    for split, value in scores.items():
        if isinstance(value, list) and value:
            return split, value[0]
        if isinstance(value, dict):
            return split, value
    return "", {}


def flatten_metric(score_block: dict[str, Any]) -> tuple[str, float | str]:
    if "main_score" in score_block:
        return "main_score", score_block["main_score"]
    for key, value in score_block.items():
        if isinstance(value, (int, float)):
            return key, value
    return "", ""


def summarize_results(output_dir: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for json_file in sorted(output_dir.rglob("*.json")):
        if json_file.name in {"summary.json", "run_metadata.json", "model_meta.json"}:
            continue
        with json_file.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        if not isinstance(payload, dict):
            continue

        scores = payload.get("scores", {})
        if not scores:
            continue
        split, score_block = first_score(scores if isinstance(scores, dict) else {})
        metric_name, metric_value = flatten_metric(score_block)
        rows.append(
            {
                "task": payload.get("task_name", json_file.stem),
                "split": split,
                "main_metric": metric_name,
                "main_score": metric_value,
                "json_path": str(json_file.as_posix()),
            }
        )
    return rows


def write_summary(output_dir: Path, rows: list[dict[str, Any]]) -> None:
    csv_path = output_dir / "summary.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["task", "split", "main_metric", "main_score", "json_path"])
        writer.writeheader()
        writer.writerows(rows)
    write_json(output_dir / "summary.json", {"results": rows})


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    eval_config = config["evaluation"]
    model_output = Path(config["model"]["output_dir"])

    model_dir = Path(args.model_dir or model_output / "final")
    output_dir = ensure_dir(args.output_dir or eval_config["output_dir"])
    task_names = args.tasks or list(eval_config["tasks"])
    batch_size = int(args.batch_size or eval_config["batch_size"])

    print_runtime()
    model = SentenceTransformer(str(model_dir))
    tasks = resolve_tasks(task_names)
    run_mteb(model, tasks, output_dir, batch_size)

    rows = summarize_results(output_dir)
    write_summary(output_dir, rows)
    print(f"summary={output_dir / 'summary.csv'}")


if __name__ == "__main__":
    main()
