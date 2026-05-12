from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("DISABLE_SAFETENSORS_CONVERSION", "1")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

from datasets import Dataset, load_dataset
from sentence_transformers import (
    SentenceTransformer,
    SentenceTransformerTrainer,
    SentenceTransformerTrainingArguments,
)
from sentence_transformers.sentence_transformer import losses
from sentence_transformers.sentence_transformer.evaluation import EmbeddingSimilarityEvaluator, SimilarityFunction
from sentence_transformers.sentence_transformer.modules import Pooling, Transformer

from utils import ensure_dir, load_config, print_runtime, set_seed, write_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a lightweight Chinese sentence embedding model.")
    parser.add_argument("--config", default="configs/default.yaml", help="Path to the YAML config.")
    parser.add_argument("--output-dir", default=None, help="Override model output directory.")
    parser.add_argument("--max-train-samples", type=int, default=None, help="Override training sample cap.")
    parser.add_argument("--max-eval-samples", type=int, default=None, help="Override evaluator sample cap.")
    parser.add_argument("--epochs", type=float, default=None, help="Override number of train epochs.")
    parser.add_argument("--batch-size", type=int, default=None, help="Override train batch size.")
    parser.add_argument("--smoke-test", action="store_true", help="Use a tiny subset for environment validation.")
    return parser.parse_args()


def build_model(base_model: str, max_seq_length: int) -> SentenceTransformer:
    transformer = Transformer(base_model, max_seq_length=max_seq_length, model_kwargs={"use_safetensors": False})
    pooling = Pooling(transformer.get_embedding_dimension(), pooling_mode="mean")
    return SentenceTransformer(modules=[transformer, pooling])


def positive_pairs(dataset: Dataset, max_samples: int, seed: int) -> Dataset:
    filtered = dataset.filter(lambda row: int(row["score"]) == 1)
    filtered = filtered.shuffle(seed=seed)
    if max_samples > 0:
        filtered = filtered.select(range(min(max_samples, len(filtered))))
    return filtered.select_columns(["sentence1", "sentence2"]).rename_columns(
        {"sentence1": "anchor", "sentence2": "positive"}
    )


def similarity_eval(dataset: Dataset, max_samples: int, seed: int) -> EmbeddingSimilarityEvaluator:
    selected = dataset.shuffle(seed=seed)
    if max_samples > 0:
        selected = selected.select(range(min(max_samples, len(selected))))
    return EmbeddingSimilarityEvaluator(
        sentences1=list(selected["sentence1"]),
        sentences2=list(selected["sentence2"]),
        scores=[float(score) for score in selected["score"]],
        main_similarity=SimilarityFunction.COSINE,
        name="lcqmc-validation",
    )


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    seed = int(config["project"]["seed"])
    set_seed(seed)
    print_runtime()

    data_config = config["data"]
    model_config = config["model"]
    train_config = config["training"]

    output_dir = Path(args.output_dir or model_config["output_dir"])
    max_train_samples = int(args.max_train_samples or data_config["max_train_samples"])
    max_eval_samples = int(args.max_eval_samples or data_config["max_eval_samples"])
    epochs = float(args.epochs or train_config["num_train_epochs"])
    batch_size = int(args.batch_size or train_config["per_device_train_batch_size"])

    if args.smoke_test:
        max_train_samples = min(max_train_samples, 128)
        max_eval_samples = min(max_eval_samples, 128)
        epochs = min(epochs, 0.05)
        batch_size = min(batch_size, 16)

    raw_train = load_dataset(data_config["train_dataset"], split=data_config["train_split"])
    raw_eval = load_dataset(data_config["train_dataset"], split=data_config["eval_split"])
    train_dataset = positive_pairs(raw_train, max_samples=max_train_samples, seed=seed)
    evaluator = similarity_eval(raw_eval, max_samples=max_eval_samples, seed=seed)

    model = build_model(model_config["base_model"], int(model_config["max_seq_length"]))
    train_loss = losses.MultipleNegativesRankingLoss(model)

    training_args = SentenceTransformerTrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=int(train_config["per_device_eval_batch_size"]),
        learning_rate=float(train_config["learning_rate"]),
        warmup_steps=float(train_config["warmup_ratio"]),
        fp16=bool(train_config["fp16"]),
        eval_strategy="steps",
        eval_steps=int(train_config["eval_steps"]),
        save_strategy="steps",
        save_steps=int(train_config["save_steps"]),
        logging_steps=int(train_config["logging_steps"]),
        save_total_limit=1,
        load_best_model_at_end=False,
        report_to=[],
    )

    trainer = SentenceTransformerTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        loss=train_loss,
        evaluator=evaluator,
    )
    trainer.train()

    final_dir = ensure_dir(output_dir / "final")
    model.save_pretrained(str(final_dir))
    write_json(
        output_dir / "training_metadata.json",
        {
            "base_model": model_config["base_model"],
            "train_dataset": data_config["train_dataset"],
            "train_split": data_config["train_split"],
            "positive_train_pairs": len(train_dataset),
            "eval_pairs": min(max_eval_samples, len(raw_eval)),
            "epochs": epochs,
            "batch_size": batch_size,
            "seed": seed,
            "smoke_test": bool(args.smoke_test),
        },
    )
    print(f"saved_model={final_dir}")


if __name__ == "__main__":
    main()
