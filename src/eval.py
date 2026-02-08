"""
Evaluation pipeline for TVD RAG assistant.

Runs retrieval + router + QA on eval questions and computes metrics.
Outputs (latest):
  - eval/results.jsonl  (per-example results)
  - eval/summary.csv    (same data in CSV format)
  - eval/calibration.png (router calibration plot)

Also saves versioned copies under:
  - eval/runs/<run-name>_results.jsonl
  - eval/runs/<run-name>_summary.csv
  - eval/runs/<run-name>_calibration.png
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

# Add src to path for imports
SRC_DIR = Path(__file__).parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from retrieve import retrieve_topk
from route import route_question
from qa import answer_question

# Paths
EVAL_DIR = Path("eval")
QUESTIONS_PATH = EVAL_DIR / "questions.jsonl"
RESULTS_PATH = EVAL_DIR / "results.jsonl"
SUMMARY_PATH = EVAL_DIR / "summary.csv"
CALIBRATION_PATH = EVAL_DIR / "calibration.png"


def load_questions(path: Path) -> list[dict]:
    """Load evaluation questions from JSONL file."""
    questions = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                questions.append(json.loads(line))
    return questions


def count_citations(text: str) -> int:
    """Count bracket citations like [1], [2], etc."""
    return len(re.findall(r"\[\d+\]", text))


def has_any_citation(text: str) -> bool:
    """Check if text contains at least one bracket citation."""
    return count_citations(text) > 0


def check_required_sources(required_sources: list[str], hit_urls: list[str], source_urls: list[str]) -> bool:
    """Check if any required source URL appears in hits or sources."""
    if not required_sources:
        return True  # No required sources specified

    all_urls = set(hit_urls) | set(source_urls)

    for req in required_sources:
        req_normalized = req.lower()
        for url in all_urls:
            if req_normalized in url.lower() or url.lower() in req_normalized:
                return True
    return False


def run_evaluation(questions: list[dict]) -> list[dict]:
    """
    Run evaluation on all questions.

    For each question:
    - Run retrieval
    - Run router
    - If route == ANSWER, run QA
    - Collect metrics
    """
    results = []

    for i, q in enumerate(questions):
        qid = q.get("id", f"q{i+1:03d}")
        question_text = q["question"]
        expected_route = q["expected_route"]
        required_sources = q.get("required_sources", [])

        print(f"[{i+1}/{len(questions)}] Processing {qid}: {question_text[:50]}...")

        # Step 1: Retrieval (use correct canon based on question ID)
        question_canon = detect_canon(qid)
        try:
            hits = retrieve_topk(question_text, k=12, canon=question_canon)
        except Exception as e:
            print(f"  ERROR in retrieval: {e}")
            hits = []

        # Compute retrieval stats
        if hits:
            top1_score = hits[0]["score"]
            topk_scores = [h["score"] for h in hits]
            topk_mean = sum(topk_scores) / len(topk_scores)
            topk_min = min(topk_scores)
            top1_title = hits[0]["doc_title"]
            top1_url = hits[0]["url"]
            hit_urls = [h["url"] for h in hits]
        else:
            top1_score = 0.0
            topk_mean = 0.0
            topk_min = 0.0
            top1_title = ""
            top1_url = ""
            hit_urls = []

        # Step 2: Router
        try:
            route_out = route_question(question_text, hits)
            pred_route = route_out["route"]
            confidence = route_out["confidence"]
            reason = route_out["reason"]
        except Exception as e:
            print(f"  ERROR in routing: {e}")
            pred_route = "DONT_KNOW"
            confidence = 0.0
            reason = f"Error: {e}"

        # Step 3: QA (only if route == ANSWER)
        answer_text = ""
        has_citations = False
        num_citations = 0
        source_urls = []

        if pred_route == "ANSWER":
            try:
                qa_out = answer_question(question_text, k=8, canon=question_canon)
                answer_text = qa_out.get("answer", "")
                sources = qa_out.get("sources", [])
                source_urls = [s.get("url", "") for s in sources]

                has_citations = has_any_citation(answer_text)
                num_citations = count_citations(answer_text)
            except Exception as e:
                print(f"  ERROR in QA: {e}")
                answer_text = f"Error: {e}"

        # Check required sources
        required_sources_hit = check_required_sources(required_sources, hit_urls, source_urls)

        # Build result record
        result = {
            "id": qid,
            "question": question_text,
            "expected_route": expected_route,
            "pred_route": pred_route,
            "confidence": round(confidence, 4),
            "reason": reason,
            "top1_score": round(top1_score, 4),
            "topk_mean": round(topk_mean, 4),
            "topk_min": round(topk_min, 4),
            "top1_title": top1_title,
            "top1_url": top1_url,
            "has_citations": has_citations,
            "num_citations": num_citations,
            "required_sources_hit": required_sources_hit if required_sources else None,
            "answer_text": answer_text,
        }

        results.append(result)

        # Print brief summary
        match = "✓" if pred_route == expected_route else "✗"
        print(f"  {match} expected={expected_route}, pred={pred_route}, conf={confidence:.2f}")

    return results


def detect_canon(question_id: str) -> str:
    """Detect canon from question ID prefix."""
    qid = question_id.lower()
    if qid.startswith("to_"):
        return "TO"
    elif qid.startswith("leg_"):
        return "LEG"
    elif qid.startswith("v3_"):
        # v3_ questions are cross-universe (timeline, sire lines, etc.)
        return "ALL"
    else:
        # v2_, q0xx, or anything else -> TVD
        return "TVD"


def compute_metrics_for_subset(results: list[dict]) -> dict:
    """Compute core metrics for a subset of results."""
    n = len(results)
    if n == 0:
        return {"total": 0, "accuracy": 0.0, "false_answer_rate": 0.0, "false_refusal_rate": 0.0}

    correct = sum(1 for r in results if r["pred_route"] == r["expected_route"])
    accuracy = correct / n

    false_answers = sum(1 for r in results if r["pred_route"] == "ANSWER" and r["expected_route"] != "ANSWER")
    non_answer_expected = sum(1 for r in results if r["expected_route"] != "ANSWER")
    false_answer_rate = false_answers / non_answer_expected if non_answer_expected > 0 else 0.0

    false_refusals = sum(1 for r in results if r["pred_route"] != "ANSWER" and r["expected_route"] == "ANSWER")
    answer_expected = sum(1 for r in results if r["expected_route"] == "ANSWER")
    false_refusal_rate = false_refusals / answer_expected if answer_expected > 0 else 0.0

    return {
        "total": n,
        "accuracy": accuracy,
        "false_answer_rate": false_answer_rate,
        "false_refusal_rate": false_refusal_rate,
    }


def compute_metrics(results: list[dict]) -> dict:
    """Compute evaluation metrics from results."""
    n = len(results)
    if n == 0:
        return {}

    # Route accuracy
    correct = sum(1 for r in results if r["pred_route"] == r["expected_route"])
    accuracy = correct / n

    # Per-class counts
    routes = ["ANSWER", "CLARIFY", "DONT_KNOW"]
    class_metrics = {}

    for route in routes:
        tp = sum(1 for r in results if r["pred_route"] == route and r["expected_route"] == route)
        fp = sum(1 for r in results if r["pred_route"] == route and r["expected_route"] != route)
        fn = sum(1 for r in results if r["pred_route"] != route and r["expected_route"] == route)

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

        class_metrics[route] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "tp": tp,
            "fp": fp,
            "fn": fn,
        }

    # False answer rate: pred ANSWER when expected != ANSWER
    false_answers = sum(1 for r in results if r["pred_route"] == "ANSWER" and r["expected_route"] != "ANSWER")
    non_answer_expected = sum(1 for r in results if r["expected_route"] != "ANSWER")
    false_answer_rate = false_answers / non_answer_expected if non_answer_expected > 0 else 0.0

    # False refusal rate: pred != ANSWER when expected == ANSWER
    false_refusals = sum(1 for r in results if r["pred_route"] != "ANSWER" and r["expected_route"] == "ANSWER")
    answer_expected = sum(1 for r in results if r["expected_route"] == "ANSWER")
    false_refusal_rate = false_refusals / answer_expected if answer_expected > 0 else 0.0

    # Citation presence rate (on pred ANSWER)
    pred_answer_results = [r for r in results if r["pred_route"] == "ANSWER"]
    if pred_answer_results:
        citation_presence = sum(1 for r in pred_answer_results if r["has_citations"]) / len(pred_answer_results)
    else:
        citation_presence = 0.0

    # Required sources hit rate (where applicable)
    with_required = [r for r in results if r["required_sources_hit"] is not None]
    if with_required:
        required_hit_rate = sum(1 for r in with_required if r["required_sources_hit"]) / len(with_required)
    else:
        required_hit_rate = None

    # Per-canon breakdown
    canon_results = {"TVD": [], "TO": [], "LEG": []}
    for r in results:
        canon = detect_canon(r["id"])
        canon_results[canon].append(r)
    
    canon_metrics = {}
    for canon, canon_res in canon_results.items():
        if canon_res:
            canon_metrics[canon] = compute_metrics_for_subset(canon_res)

    return {
        "total": n,
        "accuracy": accuracy,
        "class_metrics": class_metrics,
        "false_answer_rate": false_answer_rate,
        "false_refusal_rate": false_refusal_rate,
        "citation_presence_rate": citation_presence,
        "required_sources_hit_rate": required_hit_rate,
        "canon_metrics": canon_metrics,
    }


def print_metrics(metrics: dict) -> None:
    """Print metrics to console in a readable format."""
    print("\n" + "=" * 60)
    print("EVALUATION METRICS")
    print("=" * 60)

    print(f"\nTotal questions: {metrics['total']}")
    print(f"Route accuracy: {metrics['accuracy']:.1%}")

    print("\nPer-class metrics:")
    print("-" * 50)
    print(f"{'Route':<12} {'Precision':<12} {'Recall':<12} {'F1':<12}")
    print("-" * 50)
    for route, cm in metrics["class_metrics"].items():
        print(f"{route:<12} {cm['precision']:<12.1%} {cm['recall']:<12.1%} {cm['f1']:<12.2f}")

    print(f"\nFalse answer rate:  {metrics['false_answer_rate']:.1%}")
    print(f"False refusal rate: {metrics['false_refusal_rate']:.1%}")
    print(f"Citation presence:  {metrics['citation_presence_rate']:.1%}")

    if metrics["required_sources_hit_rate"] is not None:
        print(f"Required sources hit: {metrics['required_sources_hit_rate']:.1%}")

    # Per-canon breakdown
    if "canon_metrics" in metrics and metrics["canon_metrics"]:
        print("\n" + "-" * 60)
        print("PER-CANON BREAKDOWN")
        print("-" * 60)
        print(f"{'Canon':<8} {'N':<6} {'Accuracy':<12} {'False Ans':<12} {'False Ref':<12}")
        print("-" * 60)
        for canon in ["TVD", "TO", "LEG"]:
            if canon in metrics["canon_metrics"]:
                cm = metrics["canon_metrics"][canon]
                print(f"{canon:<8} {cm['total']:<6} {cm['accuracy']:<12.1%} {cm['false_answer_rate']:<12.1%} {cm['false_refusal_rate']:<12.1%}")

    print("=" * 60 + "\n")


def generate_calibration_plot(results: list[dict], output_path: Path) -> None:
    """
    Generate calibration plot: bucket confidence vs empirical accuracy.

    Uses bins of width 0.2 from 0 to 1.
    """
    bins = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
    bin_centers = [0.1, 0.3, 0.5, 0.7, 0.9]

    bin_data = defaultdict(list)

    for r in results:
        conf = r["confidence"]
        correct = 1 if r["pred_route"] == r["expected_route"] else 0

        for i in range(len(bins) - 1):
            if bins[i] <= conf < bins[i + 1]:
                bin_data[i].append((conf, correct))
                break
        else:
            if conf >= bins[-1]:
                bin_data[len(bins) - 2].append((conf, correct))

    avg_conf = []
    avg_acc = []
    counts = []

    for i in range(len(bins) - 1):
        data = bin_data[i]
        if data:
            confs = [d[0] for d in data]
            accs = [d[1] for d in data]
            avg_conf.append(sum(confs) / len(confs))
            avg_acc.append(sum(accs) / len(accs))
            counts.append(len(data))
        else:
            avg_conf.append(bin_centers[i])
            avg_acc.append(None)
            counts.append(0)

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot([0, 1], [0, 1], "k--", alpha=0.5, label="Perfect calibration")

    plot_conf = [c for c, a in zip(avg_conf, avg_acc) if a is not None]
    plot_acc = [a for a in avg_acc if a is not None]

    if plot_conf:
        ax.plot(plot_conf, plot_acc, "bo-", markersize=10, linewidth=2, label="Router")
        for conf, acc, cnt in zip(avg_conf, avg_acc, counts):
            if acc is not None:
                ax.annotate(
                    f"n={cnt}",
                    (conf, acc),
                    textcoords="offset points",
                    xytext=(0, 10),
                    ha="center",
                    fontsize=9,
                )

    ax.set_xlabel("Mean Predicted Confidence", fontsize=12)
    ax.set_ylabel("Empirical Accuracy (Route Correctness)", fontsize=12)
    ax.set_title("Router Calibration Plot", fontsize=14)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend(loc="lower right")
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()

    print(f"Saved calibration plot to {output_path}")


def save_results(results: list[dict], jsonl_path: Path, csv_path: Path) -> None:
    """Save results to JSONL and CSV files."""
    with jsonl_path.open("w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Saved results to {jsonl_path}")

    df = pd.DataFrame(results)
    df.to_csv(csv_path, index=False)
    print(f"Saved summary to {csv_path}")


def main() -> None:
    """Main evaluation entry point."""
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--run-name",
        default=None,
        help="Name for this eval run (e.g., TVD_router_v1). If omitted, uses a timestamp.",
    )
    args = parser.parse_args()

    run_name = args.run_name or datetime.now().strftime("run_%Y%m%d_%H%M%S")

    print("=" * 60)
    print("TVD RAG Evaluation Pipeline")
    print("=" * 60 + "\n")
    print(f"Run name: {run_name}\n")

    # Ensure eval directory exists
    EVAL_DIR.mkdir(parents=True, exist_ok=True)

    # Ensure runs directory exists
    runs_dir = EVAL_DIR / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)

    # Load questions
    if not QUESTIONS_PATH.exists():
        print(f"ERROR: Questions file not found: {QUESTIONS_PATH}")
        print("Please create eval/questions.jsonl first.")
        sys.exit(1)

    questions = load_questions(QUESTIONS_PATH)
    print(f"Loaded {len(questions)} evaluation questions\n")

    # Run evaluation
    results = run_evaluation(questions)

    # Compute and print metrics
    metrics = compute_metrics(results)
    print_metrics(metrics)

    # Save "latest" results
    save_results(results, RESULTS_PATH, SUMMARY_PATH)

    # Generate "latest" calibration plot
    generate_calibration_plot(results, CALIBRATION_PATH)

    # Save versioned copies
    run_dir = runs_dir / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    shutil.copy2(RESULTS_PATH, run_dir / "results.jsonl")
    shutil.copy2(SUMMARY_PATH, run_dir / "summary.csv")
    shutil.copy2(CALIBRATION_PATH, run_dir / "calibration.png")

    print(f"Saved versioned run as: {run_dir}/")
    print("\nEvaluation complete!")


if __name__ == "__main__":
    main()
