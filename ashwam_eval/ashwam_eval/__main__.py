"""
CLI entrypoint for Ashwam evaluation pipeline.

Usage:
    python -m ashwam_eval run --data ./data --out ./out
    python -m ashwam_eval run --data ./data --predictions ./predictions.jsonl --out ./out
"""

import argparse
import sys
from pathlib import Path

from .scorer import EvaluationScorer
from .utils import (
    format_match_result,
    load_gold_references,
    load_journals,
    load_predictions,
    save_json,
    save_jsonl,
)


def run_evaluation(
    data_dir: Path,
    predictions_path: Path | None,
    output_dir: Path,
    verbose: bool = False,
) -> None:
    """
    Run the evaluation pipeline.

    Args:
        data_dir: Directory containing journals.jsonl and gold.jsonl
        predictions_path: Path to predictions file (optional, uses sample if not provided)
        output_dir: Directory for output files
        verbose: Whether to print detailed progress
    """
    if verbose:
        print("🚀 Starting Ashwam Evaluation Pipeline")
        print(f"📂 Data directory: {data_dir}")
        print(f"📊 Output directory: {output_dir}")

    # Load data
    if verbose:
        print("\n📖 Loading data...")

    journals = load_journals(data_dir)
    gold_refs = load_gold_references(data_dir)

    if predictions_path is None:
        # Use sample predictions for demonstration
        predictions_path = data_dir / "sample_predictions.jsonl"
        if verbose:
            print(f"⚠️  No predictions provided, using sample: {predictions_path}")

    predictions = load_predictions(predictions_path)

    if verbose:
        print(f"✅ Loaded {len(journals)} journals")
        print(f"✅ Loaded {len(gold_refs)} gold references")
        print(f"✅ Loaded {len(predictions)} predictions")

    # Initialize scorer
    scorer = EvaluationScorer()

    # Score each journal
    if verbose:
        print("\n🔍 Scoring predictions...")

    journal_scores = []
    for journal_id in sorted(journals.keys()):
        if journal_id not in predictions:
            if verbose:
                print(f"⚠️  Skipping {journal_id}: no predictions")
            continue

        if journal_id not in gold_refs:
            if verbose:
                print(f"⚠️  Skipping {journal_id}: no gold reference")
            continue

        journal = journals[journal_id]
        pred = predictions[journal_id]
        gold = gold_refs[journal_id]

        score = scorer.score_single_journal(
            journal_id=journal_id,
            journal_text=journal.text,
            predictions=pred,
            gold=gold,
        )

        journal_scores.append(score)

        if verbose:
            print(
                f"  {journal_id}: P={score.precision:.2f} R={score.recall:.2f} F1={score.f1:.2f}"
            )

    # Aggregate scores
    if verbose:
        print("\n📊 Computing aggregate metrics...")

    summary = scorer.aggregate_scores(journal_scores)

    if verbose:
        print("\n✨ Overall Results:")
        print(f"  Precision: {summary.overall['precision']:.4f}")
        print(f"  Recall: {summary.overall['recall']:.4f}")
        print(f"  F1: {summary.overall['f1']:.4f}")
        polarity_acc = summary.overall['polarity_accuracy']
        polarity_str = f"{polarity_acc:.4f}" if polarity_acc is not None else "N/A"
        print(f"  Polarity Accuracy: {polarity_str}")
        print(
            f"  Evidence Coverage: {summary.overall['evidence_coverage']:.4f}"
        )

    # Write outputs
    if verbose:
        print(f"\n💾 Writing outputs to {output_dir}...")

    output_dir.mkdir(parents=True, exist_ok=True)

    # Write score summary
    summary_data = {
        "overall": summary.overall,
        "by_domain": summary.by_domain,
        "total_predicted": summary.total_predicted,
        "total_gold": summary.total_gold,
        "total_matched": summary.total_matched,
        "num_journals": summary.num_journals,
    }
    save_json(summary_data, output_dir / "score_summary.json")

    # Write per-journal scores
    per_journal_data = []
    for score in summary.per_journal_scores:
        journal_data = {
            "journal_id": score.journal_id,
            "num_predicted": score.num_predicted,
            "num_gold": score.num_gold,
            "num_matched": score.num_matched,
            "precision": round(score.precision, 4),
            "recall": round(score.recall, 4),
            "f1": round(score.f1, 4),
            "polarity_accuracy": (
                round(score.polarity_accuracy, 4)
                if score.polarity_accuracy is not None
                else None
            ),
            "intensity_bucket_accuracy": (
                round(score.intensity_bucket_accuracy, 4)
                if score.intensity_bucket_accuracy is not None
                else None
            ),
            "arousal_bucket_accuracy": (
                round(score.arousal_bucket_accuracy, 4)
                if score.arousal_bucket_accuracy is not None
                else None
            ),
            "time_bucket_accuracy": (
                round(score.time_bucket_accuracy, 4)
                if score.time_bucket_accuracy is not None
                else None
            ),
            "evidence_coverage": round(score.evidence_coverage, 4),
            "matches": [format_match_result(m) for m in score.matches],
        }
        per_journal_data.append(journal_data)

    save_jsonl(per_journal_data, output_dir / "per_journal_scores.jsonl")

    if verbose:
        print(f"✅ Wrote score_summary.json")
        print(f"✅ Wrote per_journal_scores.jsonl")
        print("\n🎉 Evaluation complete!")


def main():
    """CLI entrypoint."""
    parser = argparse.ArgumentParser(
        description="Ashwam evidence-grounded extraction evaluation",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Evaluate using sample predictions
  python -m ashwam_eval run --data ./data --out ./out

  # Evaluate using custom predictions
  python -m ashwam_eval run --data ./data --predictions ./my_preds.jsonl --out ./out

  # Verbose output
  python -m ashwam_eval run --data ./data --out ./out --verbose
        """,
    )

    parser.add_argument(
        "command",
        choices=["run"],
        help="Command to execute",
    )

    parser.add_argument(
        "--data",
        type=Path,
        required=True,
        help="Path to data directory (containing journals.jsonl and gold.jsonl)",
    )

    parser.add_argument(
        "--predictions",
        type=Path,
        default=None,
        help="Path to predictions file (defaults to sample_predictions.jsonl in data dir)",
    )

    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="Path to output directory",
    )

    parser.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        help="Print detailed progress",
    )

    args = parser.parse_args()

    if args.command == "run":
        try:
            run_evaluation(
                data_dir=args.data,
                predictions_path=args.predictions,
                output_dir=args.out,
                verbose=args.verbose,
            )
            sys.exit(0)
        except Exception as e:
            print(f"❌ Error: {e}", file=sys.stderr)
            if args.verbose:
                import traceback

                traceback.print_exc()
            sys.exit(1)


if __name__ == "__main__":
    main()
