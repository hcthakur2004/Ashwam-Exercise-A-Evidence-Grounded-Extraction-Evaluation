#!/usr/bin/env python3
"""
Evaluation runner with error handling.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from ashwam_eval.scorer import EvaluationScorer
from ashwam_eval.utils import (
    format_match_result,
    load_gold_references,
    load_journals,
    load_predictions,
    save_json,
    save_jsonl,
)

def main():
    try:
        data_dir = Path("../ashwam_exerciseA_data/ashwam_exerciseA_data/data")
        output_dir = Path("./out")
        
        print("=" * 70)
        print("ASHWAM EVALUATION PIPELINE")
        print("=" * 70)
        print(f"Data directory: {data_dir}")
        print(f"Output directory: {output_dir}\n")
        
        # Load data
        print("[1/5] Loading journals...")
        journals = load_journals(data_dir)
        print(f"      Loaded {len(journals)} journals")
        
        print("[2/5] Loading gold references...")
        gold_refs = load_gold_references(data_dir)
        print(f"      Loaded {len(gold_refs)} gold references")
        
        print("[3/5] Loading predictions...")
        predictions_path = data_dir / "sample_predictions.jsonl"
        predictions = load_predictions(predictions_path)
        print(f"      Loaded {len(predictions)} predictions\n")
        
        # Initialize scorer
        scorer = EvaluationScorer()
        
        # Score each journal
        print("[4/5] Scoring predictions...")
        journal_scores = []
        
        for journal_id in sorted(journals.keys()):
            if journal_id not in predictions:
                continue
            if journal_id not in gold_refs:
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
            print(f"      {journal_id}: P={score.precision:.2f} R={score.recall:.2f} F1={score.f1:.2f}")
        
        # Aggregate scores
        print(f"\n[5/5] Computing aggregate metrics...")
        summary = scorer.aggregate_scores(journal_scores)
        
        print("\n" + "=" * 70)
        print("RESULTS")
        print("=" * 70)
        print(f"Precision:         {summary.overall['precision']:.4f}")
        print(f"Recall:            {summary.overall['recall']:.4f}")
        print(f"F1:                {summary.overall['f1']:.4f}")
        if summary.overall['polarity_accuracy']:
            print(f"Polarity Accuracy: {summary.overall['polarity_accuracy']:.4f}")
        print(f"Evidence Coverage: {summary.overall['evidence_coverage']:.4f}")
        print("=" * 70)
        
        # Write outputs
        print(f"\nWriting outputs to {output_dir}...")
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
        print(f"  ✓ score_summary.json")
        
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
        print(f"  ✓ per_journal_scores.jsonl")
        
        print("\n" + "=" * 70)
        print("EVALUATION COMPLETE!")
        print("=" * 70)
        
        return 0
        
    except Exception as e:
        print(f"\n{'=' * 70}")
        print(f"ERROR")
        print(f"{'=' * 70}")
        print(f"{e}\n")
        import traceback
        traceback.print_exc()
        return 1

if __name__ == "__main__":
    sys.exit(main())
