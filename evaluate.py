"""
evaluate.py
-----------
Evaluates the RAG pipeline using RAGAS metrics:
  - Faithfulness:       Are answers grounded in retrieved context? (hallucination check)
  - Answer Relevancy:   Does the answer address the question asked?
  - Context Precision:  Are the retrieved chunks actually relevant to the question?

You need to create an evaluation dataset (eval_dataset.json) with manually written
question/answer pairs before running this script.

Usage:
    python evaluate.py

Output:
    Prints a results table to the console and saves results to eval_results.json
"""

import json
import logging
from pathlib import Path
from datetime import datetime

from datasets import Dataset
from ragas import evaluate
from ragas.metrics import faithfulness, answer_relevancy, context_precision

from query_engine import get_engine
from config import EVAL_DATASET_PATH

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


EXAMPLE_EVAL_DATASET = [
    # Replace these with questions and ground truth answers based on YOUR documents.
    # Ground truth = the correct answer you'd expect, written by hand.
    {
        "question": "What are the primary revenue streams described in the documents?",
        "ground_truth": "Replace this with the actual correct answer from your documents.",
    },
    {
        "question": "What risks or challenges are mentioned most frequently?",
        "ground_truth": "Replace this with the actual correct answer from your documents.",
    },
    {
        "question": "What time period do these documents cover?",
        "ground_truth": "Replace this with the actual correct answer from your documents.",
    },
]


def load_eval_dataset():
    """Load evaluation Q&A pairs from file, or use examples if file doesn't exist."""
    eval_path = Path(EVAL_DATASET_PATH)
    if eval_path.exists():
        with open(eval_path) as f:
            dataset = json.load(f)
        logger.info(f"Loaded {len(dataset)} eval questions from '{EVAL_DATASET_PATH}'.")
    else:
        logger.warning(
            f"No eval dataset found at '{EVAL_DATASET_PATH}'. "
            f"Using example questions — replace these with real Q&A pairs for meaningful results. "
            f"See eval_dataset.json.example for the expected format."
        )
        dataset = EXAMPLE_EVAL_DATASET

    return dataset


def run_queries(engine, eval_data):
    """Run each eval question through the RAG pipeline and collect answers + contexts."""
    results = []
    for i, item in enumerate(eval_data):
        question = item["question"]
        logger.info(f"[{i+1}/{len(eval_data)}] Querying: {question[:80]}...")

        try:
            response = engine.query(question)
            answer = str(response)
            contexts = [node.text for node in response.source_nodes] if hasattr(response, "source_nodes") else []

            results.append({
                "question": question,
                "answer": answer,
                "contexts": contexts,
                "ground_truth": item.get("ground_truth", ""),
            })
        except Exception as e:
            logger.error(f"Query failed for question '{question[:50]}...': {e}")
            results.append({
                "question": question,
                "answer": f"ERROR: {e}",
                "contexts": [],
                "ground_truth": item.get("ground_truth", ""),
            })

    return results


def compute_ragas_scores(results):
    """Run RAGAS evaluation metrics on the collected results."""
    dataset = Dataset.from_dict({
        "question": [r["question"] for r in results],
        "answer": [r["answer"] for r in results],
        "contexts": [r["contexts"] for r in results],
        "ground_truth": [r["ground_truth"] for r in results],
    })

    logger.info("Running RAGAS evaluation (this calls the OpenAI API)...")
    scores = evaluate(
        dataset,
        metrics=[faithfulness, answer_relevancy, context_precision],
    )
    return scores


def print_results(scores):
    """Print a formatted results table."""
    print("\n" + "=" * 50)
    print("RAGAS EVALUATION RESULTS")
    print("=" * 50)
    print(f"{'Metric':<25} {'Score':>10}")
    print("-" * 36)
    print(f"{'Faithfulness':<25} {scores['faithfulness']:>10.4f}")
    print(f"{'Answer Relevancy':<25} {scores['answer_relevancy']:>10.4f}")
    print(f"{'Context Precision':<25} {scores['context_precision']:>10.4f}")
    print("=" * 50)
    print("\nScore guide: 0.0 (worst) → 1.0 (best)")
    print("Aim for > 0.80 on faithfulness and answer relevancy for a strong result.")


def save_results(scores, results):
    """Save detailed results to JSON for future reference."""
    output = {
        "evaluated_at": datetime.now().isoformat(),
        "summary": {
            "faithfulness": scores["faithfulness"],
            "answer_relevancy": scores["answer_relevancy"],
            "context_precision": scores["context_precision"],
        },
        "per_question": results,
    }
    with open("eval_results.json", "w") as f:
        json.dump(output, f, indent=2)
    logger.info("Detailed results saved to eval_results.json")


def main():
    eval_data = load_eval_dataset()
    engine = get_engine()
    results = run_queries(engine, eval_data)
    scores = compute_ragas_scores(results)
    print_results(scores)
    save_results(scores, results)


if __name__ == "__main__":
    main()
