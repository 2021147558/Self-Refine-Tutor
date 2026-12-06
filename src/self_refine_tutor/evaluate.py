import argparse
import csv
import gc
import re
from decimal import Decimal
from pathlib import Path

from .model import MODEL_IDS, QwenGenerator
from .tutor import Tutor

STUDENT_ANSWER = "I am not sure, but my answer may be wrong."
NUMBER = re.compile(r"-?\d+(?:\.\d+)?")


def extract_gold(answer: str) -> Decimal:
    _, marker, number = answer.rpartition("####")
    if not marker:
        raise ValueError("GSM8K answer is missing the #### marker.")
    return Decimal(number.strip().replace(",", ""))


def extract_prediction(answer: str) -> Decimal | None:
    """Use the last number, matching the notebook's extraction heuristic."""
    numbers = NUMBER.findall(answer.replace(",", ""))
    return Decimal(numbers[-1]) if numbers else None


def evaluate_model(tutor: Tutor, samples, model_id: str) -> list[dict]:
    results = []
    for index, sample in enumerate(samples):
        question = sample["question"]
        gold = extract_gold(sample["answer"])
        direct_output = tutor.solution(question, temperature=0.1)
        feedback, refined_output = tutor.refine(question, STUDENT_ANSWER)
        direct_prediction = extract_prediction(direct_output)
        refined_prediction = extract_prediction(refined_output)
        results.append({
            "model": model_id,
            "index": index,
            "question": question,
            "gold": gold,
            "direct_prediction": direct_prediction,
            "refined_prediction": refined_prediction,
            "direct_correct": direct_prediction == gold,
            "refined_correct": refined_prediction == gold,
            "direct_output": direct_output,
            "feedback": feedback,
            "refined_output": refined_output,
        })
    return results


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare direct and refined answers on GSM8K.")
    parser.add_argument("--model", choices=MODEL_IDS, action="append", help="Repeat to select multiple models.")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--samples", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    args = parser.parse_args()
    if args.samples < 1:
        parser.error("--samples must be at least 1")

    import torch
    from datasets import load_dataset
    from transformers import set_seed

    dataset = load_dataset("openai/gsm8k", "main", split="test")
    if args.samples > len(dataset):
        parser.error(f"--samples must be at most {len(dataset)}")
    samples = dataset.select(range(args.samples))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary = []
    for model_id in dict.fromkeys(args.model or MODEL_IDS):
        print(f"Evaluating {model_id} on {len(samples)} samples", flush=True)
        set_seed(args.seed)
        tutor = Tutor(QwenGenerator(model_id, args.device))
        results = evaluate_model(tutor, samples, model_id)
        write_csv(args.output_dir / f"{model_id.split('/')[-1]}.csv", results)
        for method in ("direct", "refined"):
            correct = sum(row[f"{method}_correct"] for row in results)
            accuracy = correct / len(results)
            summary.append({
                "model": model_id,
                "method": method,
                "samples": len(results),
                "correct": correct,
                "accuracy": accuracy,
                "seed": args.seed,
            })
            print(f"  {method}: {correct}/{len(results)} ({accuracy:.1%})", flush=True)
        del tutor
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    write_csv(args.output_dir / "summary.csv", summary)


if __name__ == "__main__":
    main()
