"""
Evaluation scorer for evidence-grounded extraction.

Computes precision, recall, F1, and attribute accuracy metrics
without relying on canonical labels.
"""

from collections import defaultdict
from typing import List, Optional

from .matcher import EvidenceMatcher
from .schema import (
    Domain,
    GoldReference,
    JournalScore,
    MatchResult,
    PredictionOutput,
    ScoreSummary,
    SemanticObject,
)


class EvaluationScorer:
    """
    Computes evaluation metrics for evidence-grounded extraction.

    Metrics computed:
    - Object-level precision/recall/F1 (based on evidence overlap)
    - Polarity accuracy (among matched pairs)
    - Bucket accuracy (intensity/arousal/time)
    - Evidence coverage (% valid evidence spans)
    """

    def __init__(
        self,
        matcher: Optional[EvidenceMatcher] = None,
    ):
        """
        Initialize scorer.

        Args:
            matcher: EvidenceMatcher instance (defaults to new instance)
        """
        self.matcher = matcher or EvidenceMatcher()

    def check_evidence_validity(
        self, item: SemanticObject, journal_text: str
    ) -> bool:
        """
        Check if evidence_span is valid substring of journal text.

        Args:
            item: Semantic object to validate
            journal_text: Source journal text

        Returns:
            True if evidence_span is exact substring of journal_text
        """
        return item.evidence_span in journal_text

    def compute_evidence_coverage(
        self, predictions: List[SemanticObject], journal_text: str
    ) -> float:
        """
        Compute evidence coverage: % of items with valid evidence spans.

        Args:
            predictions: List of predicted semantic objects
            journal_text: Source journal text

        Returns:
            Coverage ratio (0-1)
        """
        if not predictions:
            return 1.0  # No predictions = no invalid evidence

        valid_count = sum(
            1
            for item in predictions
            if self.check_evidence_validity(item, journal_text)
        )

        return valid_count / len(predictions)

    def score_single_journal(
        self,
        journal_id: str,
        journal_text: str,
        predictions: PredictionOutput,
        gold: GoldReference,
    ) -> JournalScore:
        """
        Score predictions for a single journal.

        Args:
            journal_id: Journal identifier
            journal_text: Source journal text
            predictions: Predicted semantic objects
            gold: Gold reference objects

        Returns:
            JournalScore with metrics and match details
        """
        pred_items = predictions.items
        gold_items = gold.items

        # Match items
        matches, unmatched_pred, unmatched_gold = self.matcher.match_items(
            pred_items, gold_items
        )

        # Build match results
        match_results = []

        # True positives (matched pairs)
        for pred_idx, gold_idx, overlap in matches:
            pred_item = pred_items[pred_idx]
            gold_item = gold_items[gold_idx]

            # Check attribute correctness
            polarity_correct = pred_item.polarity == gold_item.polarity

            # Intensity bucket (for non-emotion domains)
            intensity_correct = None
            if gold_item.domain != Domain.EMOTION:
                intensity_correct = self.matcher.check_bucket_match(
                    pred_item.intensity_bucket, gold_item.intensity_bucket
                )

            # Arousal bucket (for emotion domain)
            arousal_correct = None
            if gold_item.domain == Domain.EMOTION:
                arousal_correct = self.matcher.check_bucket_match(
                    pred_item.arousal_bucket, gold_item.arousal_bucket
                )

            # Time bucket
            time_correct = self.matcher.check_bucket_match(
                pred_item.time_bucket, gold_item.time_bucket
            )

            match_results.append(
                MatchResult(
                    pred_item=pred_item,
                    gold_item=gold_item,
                    match_type="TP",
                    overlap_score=overlap,
                    polarity_correct=polarity_correct,
                    intensity_bucket_correct=intensity_correct,
                    arousal_bucket_correct=arousal_correct,
                    time_bucket_correct=time_correct,
                )
            )

        # False positives (unmatched predictions)
        for pred_idx in unmatched_pred:
            match_results.append(
                MatchResult(
                    pred_item=pred_items[pred_idx],
                    gold_item=None,
                    match_type="FP",
                    overlap_score=0.0,
                )
            )

        # False negatives (unmatched gold)
        for gold_idx in unmatched_gold:
            match_results.append(
                MatchResult(
                    pred_item=None,
                    gold_item=gold_items[gold_idx],
                    match_type="FN",
                    overlap_score=0.0,
                )
            )

        # Calculate metrics
        tp = len(matches)
        fp = len(unmatched_pred)
        fn = len(unmatched_gold)

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if (precision + recall) > 0
            else 0.0
        )

        # Attribute accuracy (only for matched pairs)
        polarity_accuracy = None
        intensity_accuracy = None
        arousal_accuracy = None
        time_accuracy = None

        if tp > 0:
            tp_matches = [m for m in match_results if m.match_type == "TP"]

            # Polarity accuracy
            polarity_correct = sum(
                1 for m in tp_matches if m.polarity_correct
            )
            polarity_accuracy = polarity_correct / len(tp_matches)

            # Intensity bucket accuracy
            intensity_items = [
                m for m in tp_matches if m.intensity_bucket_correct is not None
            ]
            if intensity_items:
                intensity_correct = sum(
                    1 for m in intensity_items if m.intensity_bucket_correct
                )
                intensity_accuracy = intensity_correct / len(intensity_items)

            # Arousal bucket accuracy
            arousal_items = [
                m for m in tp_matches if m.arousal_bucket_correct is not None
            ]
            if arousal_items:
                arousal_correct = sum(
                    1 for m in arousal_items if m.arousal_bucket_correct
                )
                arousal_accuracy = arousal_correct / len(arousal_items)

            # Time bucket accuracy
            time_correct = sum(
                1 for m in tp_matches if m.time_bucket_correct
            )
            time_accuracy = time_correct / len(tp_matches)

        # Evidence coverage
        evidence_coverage = self.compute_evidence_coverage(
            pred_items, journal_text
        )

        return JournalScore(
            journal_id=journal_id,
            num_predicted=len(pred_items),
            num_gold=len(gold_items),
            num_matched=tp,
            precision=precision,
            recall=recall,
            f1=f1,
            polarity_accuracy=polarity_accuracy,
            intensity_bucket_accuracy=intensity_accuracy,
            arousal_bucket_accuracy=arousal_accuracy,
            time_bucket_accuracy=time_accuracy,
            evidence_coverage=evidence_coverage,
            matches=match_results,
        )

    def aggregate_scores(
        self, journal_scores: List[JournalScore]
    ) -> ScoreSummary:
        """
        Aggregate scores across multiple journals.

        Args:
            journal_scores: List of JournalScore objects

        Returns:
            ScoreSummary with overall and per-domain metrics
        """
        if not journal_scores:
            return ScoreSummary(
                overall={},
                by_domain={},
                total_predicted=0,
                total_gold=0,
                total_matched=0,
                num_journals=0,
                per_journal_scores=[],
            )

        # Overall aggregation
        total_predicted = sum(s.num_predicted for s in journal_scores)
        total_gold = sum(s.num_gold for s in journal_scores)
        total_matched = sum(s.num_matched for s in journal_scores)

        total_tp = total_matched
        total_fp = total_predicted - total_matched
        total_fn = total_gold - total_matched

        overall_precision = (
            total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
        )
        overall_recall = (
            total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
        )
        overall_f1 = (
            2 * overall_precision * overall_recall / (overall_precision + overall_recall)
            if (overall_precision + overall_recall) > 0
            else 0.0
        )

        # Aggregate attribute accuracy (weighted by number of matches per journal)
        polarity_scores = [
            (s.polarity_accuracy, s.num_matched)
            for s in journal_scores
            if s.polarity_accuracy is not None
        ]
        overall_polarity_accuracy = (
            sum(acc * weight for acc, weight in polarity_scores)
            / sum(weight for _, weight in polarity_scores)
            if polarity_scores
            else None
        )

        intensity_scores = [
            (s.intensity_bucket_accuracy, s.num_matched)
            for s in journal_scores
            if s.intensity_bucket_accuracy is not None
        ]
        overall_intensity_accuracy = (
            sum(acc * weight for acc, weight in intensity_scores)
            / sum(weight for _, weight in intensity_scores)
            if intensity_scores
            else None
        )

        arousal_scores = [
            (s.arousal_bucket_accuracy, s.num_matched)
            for s in journal_scores
            if s.arousal_bucket_accuracy is not None
        ]
        overall_arousal_accuracy = (
            sum(acc * weight for acc, weight in arousal_scores)
            / sum(weight for _, weight in arousal_scores)
            if arousal_scores
            else None
        )

        time_scores = [
            (s.time_bucket_accuracy, s.num_matched)
            for s in journal_scores
            if s.time_bucket_accuracy is not None
        ]
        overall_time_accuracy = (
            sum(acc * weight for acc, weight in time_scores)
            / sum(weight for _, weight in time_scores)
            if time_scores
            else None
        )

        evidence_scores = [s.evidence_coverage for s in journal_scores]
        overall_evidence_coverage = (
            sum(evidence_scores) / len(evidence_scores) if evidence_scores else 1.0
        )

        overall = {
            "precision": round(overall_precision, 4),
            "recall": round(overall_recall, 4),
            "f1": round(overall_f1, 4),
            "polarity_accuracy": (
                round(overall_polarity_accuracy, 4)
                if overall_polarity_accuracy is not None
                else None
            ),
            "intensity_bucket_accuracy": (
                round(overall_intensity_accuracy, 4)
                if overall_intensity_accuracy is not None
                else None
            ),
            "arousal_bucket_accuracy": (
                round(overall_arousal_accuracy, 4)
                if overall_arousal_accuracy is not None
                else None
            ),
            "time_bucket_accuracy": (
                round(overall_time_accuracy, 4)
                if overall_time_accuracy is not None
                else None
            ),
            "evidence_coverage": round(overall_evidence_coverage, 4),
        }

        # Per-domain breakdown
        domain_stats = defaultdict(
            lambda: {
                "tp": 0,
                "fp": 0,
                "fn": 0,
                "polarity_correct": 0,
                "intensity_correct": 0,
                "arousal_correct": 0,
                "time_correct": 0,
                "intensity_total": 0,
                "arousal_total": 0,
            }
        )

        for score in journal_scores:
            for match in score.matches:
                if match.match_type == "TP":
                    domain = match.gold_item.domain
                    domain_stats[domain]["tp"] += 1

                    if match.polarity_correct:
                        domain_stats[domain]["polarity_correct"] += 1

                    if match.intensity_bucket_correct is not None:
                        domain_stats[domain]["intensity_total"] += 1
                        if match.intensity_bucket_correct:
                            domain_stats[domain]["intensity_correct"] += 1

                    if match.arousal_bucket_correct is not None:
                        domain_stats[domain]["arousal_total"] += 1
                        if match.arousal_bucket_correct:
                            domain_stats[domain]["arousal_correct"] += 1

                    if match.time_bucket_correct:
                        domain_stats[domain]["time_correct"] += 1

                elif match.match_type == "FP":
                    domain = match.pred_item.domain
                    domain_stats[domain]["fp"] += 1

                elif match.match_type == "FN":
                    domain = match.gold_item.domain
                    domain_stats[domain]["fn"] += 1

        by_domain = {}
        for domain, stats in domain_stats.items():
            tp = stats["tp"]
            fp = stats["fp"]
            fn = stats["fn"]

            precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1 = (
                2 * precision * recall / (precision + recall)
                if (precision + recall) > 0
                else 0.0
            )

            by_domain[domain] = {
                "precision": round(precision, 4),
                "recall": round(recall, 4),
                "f1": round(f1, 4),
                "polarity_accuracy": (
                    round(stats["polarity_correct"] / tp, 4) if tp > 0 else None
                ),
                "intensity_bucket_accuracy": (
                    round(
                        stats["intensity_correct"] / stats["intensity_total"], 4
                    )
                    if stats["intensity_total"] > 0
                    else None
                ),
                "arousal_bucket_accuracy": (
                    round(stats["arousal_correct"] / stats["arousal_total"], 4)
                    if stats["arousal_total"] > 0
                    else None
                ),
                "time_bucket_accuracy": (
                    round(stats["time_correct"] / tp, 4) if tp > 0 else None
                ),
            }

        return ScoreSummary(
            overall=overall,
            by_domain=by_domain,
            total_predicted=total_predicted,
            total_gold=total_gold,
            total_matched=total_matched,
            num_journals=len(journal_scores),
            per_journal_scores=journal_scores,
        )
