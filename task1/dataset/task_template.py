"""
Starter template for the LLM Watermark Localization task.

This file demonstrates how to:

1. Load train, validation, and test JSONL files.
2. Inspect the token-level dataset format.
3. Generate reproducible random confidence scores for each test token.
4. Validate the prediction structure.
5. Save predictions as submission.jsonl.

Prediction convention:

    score close to 0.0 -> token is likely non-watermarked
    score close to 1.0 -> token is likely watermarked

Participants may replace the random baseline with their own detector,
classifier, model, preprocessing, features, or postprocessing method.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path
from typing import Any, Iterable


DEFAULT_TRAIN_PATH = Path("train.jsonl")
DEFAULT_VALIDATION_PATH = Path("validation.jsonl")
DEFAULT_TEST_PATH = Path("test.jsonl")
DEFAULT_OUTPUT_PATH = Path("submission.jsonl")
DEFAULT_SEED = 22


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Load a JSONL file into memory."""
    if not path.is_file():
        raise FileNotFoundError(f"File does not exist: {path}")

    rows: list[dict[str, Any]] = []

    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()

            if not line:
                continue

            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"{path}:{line_number}: invalid JSON: {exc}"
                ) from exc

            if not isinstance(row, dict):
                raise ValueError(
                    f"{path}:{line_number}: expected a JSON object"
                )

            rows.append(row)

    return rows


def write_jsonl(
    path: Path,
    rows: Iterable[dict[str, Any]],
) -> None:
    """Write rows to a JSONL file atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)

    temporary_path = path.with_suffix(path.suffix + ".tmp")

    with temporary_path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(
                json.dumps(
                    row,
                    ensure_ascii=False,
                    separators=(",", ":"),
                )
            )
            handle.write("\n")

    temporary_path.replace(path)


def validate_dataset_split(
    rows: list[dict[str, Any]],
    *,
    split_name: str,
    labels_required: bool,
) -> None:
    """Validate the fields needed by the starter template."""
    seen_document_ids: set[str] = set()

    for row_index, row in enumerate(rows, start=1):
        document_id = row.get("document_id")
        token_ids = row.get("token_ids")
        token_pieces = row.get("token_pieces")

        if not isinstance(document_id, str) or not document_id:
            raise ValueError(
                f"{split_name} row {row_index}: "
                "document_id must be a non-empty string"
            )

        if document_id in seen_document_ids:
            raise ValueError(
                f"{split_name}: duplicate document_id {document_id!r}"
            )

        seen_document_ids.add(document_id)

        if not isinstance(token_ids, list):
            raise ValueError(
                f"{split_name} {document_id}: token_ids must be a list"
            )

        if not token_ids:
            raise ValueError(
                f"{split_name} {document_id}: token_ids must not be empty"
            )

        if not isinstance(token_pieces, list):
            raise ValueError(
                f"{split_name} {document_id}: token_pieces must be a list"
            )

        if len(token_pieces) != len(token_ids):
            raise ValueError(
                f"{split_name} {document_id}: expected "
                f"{len(token_ids)} token_pieces, got {len(token_pieces)}"
            )

        if labels_required:
            labels = row.get("labels")

            if not isinstance(labels, list):
                raise ValueError(
                    f"{split_name} {document_id}: labels must be a list"
                )

            if len(labels) != len(token_ids):
                raise ValueError(
                    f"{split_name} {document_id}: expected "
                    f"{len(token_ids)} labels, got {len(labels)}"
                )

            if any(label not in (0, 1) for label in labels):
                raise ValueError(
                    f"{split_name} {document_id}: labels must contain "
                    "only 0 and 1"
                )


def print_dataset_summary(
    split_name: str,
    rows: list[dict[str, Any]],
) -> None:
    """Print a short summary of a dataset split."""
    token_count = sum(len(row["token_ids"]) for row in rows)

    lengths = [len(row["token_ids"]) for row in rows]

    print(
        f"{split_name:10s}: "
        f"{len(rows):4d} documents, "
        f"{token_count:8d} tokens, "
        f"min={min(lengths)}, "
        f"max={max(lengths)}"
    )


def inspect_example(
    split_name: str,
    rows: list[dict[str, Any]],
    *,
    maximum_tokens: int = 12,
) -> None:
    """Print a small example from a split."""
    if not rows:
        return

    row = rows[0]
    token_count = len(row["token_ids"])
    preview_length = min(maximum_tokens, token_count)

    print()
    print(f"Example from {split_name}:")
    print(f"  document_id: {row['document_id']}")
    print(f"  number of tokens: {token_count}")
    print(f"  token_ids[:{preview_length}]:")
    print(f"    {row['token_ids'][:preview_length]}")
    print(f"  token_pieces[:{preview_length}]:")
    print(f"    {row['token_pieces'][:preview_length]}")

    if "labels" in row:
        print(f"  labels[:{preview_length}]:")
        print(f"    {row['labels'][:preview_length]}")


def generate_random_predictions(
    test_rows: list[dict[str, Any]],
    *,
    seed: int,
) -> list[dict[str, Any]]:
    """
    Generate one random confidence score in [0, 1] per test token.

    Replace this function with your own localization method.
    """
    rng = random.Random(seed)
    predictions: list[dict[str, Any]] = []

    for row in test_rows:
        token_count = len(row["token_ids"])

        scores = [
            rng.random()
            for _ in range(token_count)
        ]

        predictions.append(
            {
                "document_id": row["document_id"],
                "scores": scores,
            }
        )

    return predictions


def validate_predictions(
    predictions: list[dict[str, Any]],
    test_rows: list[dict[str, Any]],
) -> None:
    """Validate the required submission structure."""
    expected_lengths = {
        row["document_id"]: len(row["token_ids"])
        for row in test_rows
    }

    seen_document_ids: set[str] = set()

    if len(predictions) != len(test_rows):
        raise ValueError(
            f"Expected {len(test_rows)} prediction rows, "
            f"got {len(predictions)}"
        )

    for row_index, row in enumerate(predictions, start=1):
        if set(row.keys()) != {"document_id", "scores"}:
            raise ValueError(
                f"Prediction row {row_index} must contain exactly "
                "'document_id' and 'scores'"
            )

        document_id = row["document_id"]
        scores = row["scores"]

        if not isinstance(document_id, str) or not document_id:
            raise ValueError(
                f"Prediction row {row_index}: invalid document_id"
            )

        if document_id in seen_document_ids:
            raise ValueError(
                f"Duplicate prediction for {document_id!r}"
            )

        seen_document_ids.add(document_id)

        if document_id not in expected_lengths:
            raise ValueError(
                f"Unexpected document_id {document_id!r}"
            )

        if not isinstance(scores, list):
            raise ValueError(
                f"{document_id}: scores must be a list"
            )

        expected_length = expected_lengths[document_id]

        if len(scores) != expected_length:
            raise ValueError(
                f"{document_id}: expected {expected_length} scores, "
                f"got {len(scores)}"
            )

        for score_index, score in enumerate(scores):
            if isinstance(score, bool) or not isinstance(
                score,
                (int, float),
            ):
                raise ValueError(
                    f"{document_id}: scores[{score_index}] "
                    "must be numeric"
                )

            score_float = float(score)

            if not math.isfinite(score_float):
                raise ValueError(
                    f"{document_id}: scores[{score_index}] "
                    "must be finite"
                )

            if not 0.0 <= score_float <= 1.0:
                raise ValueError(
                    f"{document_id}: scores[{score_index}] "
                    f"is outside [0, 1]: {score_float}"
                )

    expected_ids = set(expected_lengths)

    missing = expected_ids - seen_document_ids

    if missing:
        raise ValueError(
            f"Missing predictions for {len(missing)} document(s), "
            f"for example: {sorted(missing)[:5]}"
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Starter template for the LLM Watermark Localization task."
        )
    )
    parser.add_argument(
        "--train",
        type=Path,
        default=DEFAULT_TRAIN_PATH,
        help="Path to train.jsonl.",
    )
    parser.add_argument(
        "--validation",
        type=Path,
        default=DEFAULT_VALIDATION_PATH,
        help="Path to validation.jsonl.",
    )
    parser.add_argument(
        "--test",
        type=Path,
        default=DEFAULT_TEST_PATH,
        help="Path to test.jsonl.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help="Path for submission.jsonl.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help="Random seed for the example baseline.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    train_path = args.train.resolve()
    validation_path = args.validation.resolve()
    test_path = args.test.resolve()
    output_path = args.output.resolve()

    train_rows = read_jsonl(train_path)
    validation_rows = read_jsonl(validation_path)
    test_rows = read_jsonl(test_path)

    validate_dataset_split(
        train_rows,
        split_name="train",
        labels_required=True,
    )
    validate_dataset_split(
        validation_rows,
        split_name="validation",
        labels_required=True,
    )
    validate_dataset_split(
        test_rows,
        split_name="test",
        labels_required=False,
    )

    print("Dataset summary")
    print_dataset_summary("train", train_rows)
    print_dataset_summary("validation", validation_rows)
    print_dataset_summary("test", test_rows)

    inspect_example("train", train_rows)
    inspect_example("validation", validation_rows)
    inspect_example("test", test_rows)

    predictions = generate_random_predictions(
        test_rows,
        seed=args.seed,
    )

    validate_predictions(
        predictions,
        test_rows,
    )

    write_jsonl(
        output_path,
        predictions,
    )

    total_prediction_count = sum(
        len(row["scores"])
        for row in predictions
    )

    print()
    print("Submission created")
    print("------------------")
    print(f"Output:    {output_path}")
    print(f"Documents: {len(predictions)}")
    print(f"Scores:    {total_prediction_count}")
    print(f"Seed:      {args.seed}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
