"""Tests for the evaluation scorer."""

import pytest

from ashwam_eval.schema import (
    Bucket,
    Domain,
    GoldReference,
    Polarity,
    PredictionOutput,
    SemanticObject,
    TimeBucket,
)
from ashwam_eval.scorer import EvaluationScorer


@pytest.fixture
def scorer():
    """Create a scorer with default settings."""
    return EvaluationScorer()


class TestEvidenceValidation:
    """Test evidence span validation."""

    def test_valid_evidence(self, scorer):
        """Test valid evidence span."""
        item = SemanticObject(
            domain=Domain.SYMPTOM,
            text="headache",
            evidence_span="dull headache",
            polarity=Polarity.PRESENT,
            time_bucket=TimeBucket.TODAY,
        )

        journal_text = "I have a dull headache today"
        assert scorer.check_evidence_validity(item, journal_text) is True

    def test_invalid_evidence(self, scorer):
        """Test invalid evidence span."""
        item = SemanticObject(
            domain=Domain.SYMPTOM,
            text="headache",
            evidence_span="sharp migraine",  # Not in text
            polarity=Polarity.PRESENT,
            time_bucket=TimeBucket.TODAY,
        )

        journal_text = "I have a dull headache today"
        assert scorer.check_evidence_validity(item, journal_text) is False

    def test_case_sensitive_validation(self, scorer):
        """Test that evidence validation is case-sensitive."""
        item = SemanticObject(
            domain=Domain.SYMPTOM,
            text="headache",
            evidence_span="Dull Headache",  # Different case
            polarity=Polarity.PRESENT,
            time_bucket=TimeBucket.TODAY,
        )

        journal_text = "I have a dull headache today"
        # Should fail because case doesn't match
        assert scorer.check_evidence_validity(item, journal_text) is False


class TestEvidenceCoverage:
    """Test evidence coverage calculation."""

    def test_full_coverage(self, scorer):
        """Test 100% coverage."""
        items = [
            SemanticObject(
                domain=Domain.SYMPTOM,
                text="headache",
                evidence_span="dull headache",
                polarity=Polarity.PRESENT,
                time_bucket=TimeBucket.TODAY,
            ),
            SemanticObject(
                domain=Domain.FOOD,
                text="coffee",
                evidence_span="coffee",
                polarity=Polarity.PRESENT,
                time_bucket=TimeBucket.TODAY,
            ),
        ]

        journal_text = "I had coffee and now have a dull headache"
        coverage = scorer.compute_evidence_coverage(items, journal_text)
        assert coverage == 1.0

    def test_partial_coverage(self, scorer):
        """Test partial coverage."""
        items = [
            SemanticObject(
                domain=Domain.SYMPTOM,
                text="headache",
                evidence_span="dull headache",
                polarity=Polarity.PRESENT,
                time_bucket=TimeBucket.TODAY,
            ),
            SemanticObject(
                domain=Domain.FOOD,
                text="coffee",
                evidence_span="tea",  # Invalid
                polarity=Polarity.PRESENT,
                time_bucket=TimeBucket.TODAY,
            ),
        ]

        journal_text = "I had coffee and now have a dull headache"
        coverage = scorer.compute_evidence_coverage(items, journal_text)
        assert coverage == 0.5

    def test_empty_predictions(self, scorer):
        """Test coverage with no predictions."""
        coverage = scorer.compute_evidence_coverage([], "some text")
        assert coverage == 1.0  # No predictions = no invalid evidence


class TestSingleJournalScoring:
    """Test scoring for individual journals."""

    def test_perfect_match(self, scorer):
        """Test perfect prediction."""
        pred = PredictionOutput(
            journal_id="J001",
            items=[
                SemanticObject(
                    domain=Domain.SYMPTOM,
                    text="headache",
                    evidence_span="dull headache",
                    polarity=Polarity.PRESENT,
                    intensity_bucket=Bucket.MEDIUM,
                    time_bucket=TimeBucket.TODAY,
                )
            ],
        )

        gold = GoldReference(
            journal_id="J001",
            items=[
                SemanticObject(
                    domain=Domain.SYMPTOM,
                    text="headache",
                    evidence_span="dull headache",
                    polarity=Polarity.PRESENT,
                    intensity_bucket=Bucket.MEDIUM,
                    time_bucket=TimeBucket.TODAY,
                )
            ],
        )

        journal_text = "I have a dull headache"

        score = scorer.score_single_journal("J001", journal_text, pred, gold)

        assert score.num_predicted == 1
        assert score.num_gold == 1
        assert score.num_matched == 1
        assert score.precision == 1.0
        assert score.recall == 1.0
        assert score.f1 == 1.0
        assert score.polarity_accuracy == 1.0
        assert score.intensity_bucket_accuracy == 1.0
        assert score.time_bucket_accuracy == 1.0
        assert score.evidence_coverage == 1.0

    def test_false_positive(self, scorer):
        """Test false positive (extra prediction)."""
        pred = PredictionOutput(
            journal_id="J001",
            items=[
                SemanticObject(
                    domain=Domain.SYMPTOM,
                    text="headache",
                    evidence_span="dull headache",
                    polarity=Polarity.PRESENT,
                    time_bucket=TimeBucket.TODAY,
                ),
                SemanticObject(
                    domain=Domain.SYMPTOM,
                    text="stomachache",
                    evidence_span="stomach pain",
                    polarity=Polarity.PRESENT,
                    time_bucket=TimeBucket.TODAY,
                ),
            ],
        )

        gold = GoldReference(
            journal_id="J001",
            items=[
                SemanticObject(
                    domain=Domain.SYMPTOM,
                    text="headache",
                    evidence_span="dull headache",
                    polarity=Polarity.PRESENT,
                    time_bucket=TimeBucket.TODAY,
                )
            ],
        )

        journal_text = "I have a dull headache and stomach pain"

        score = scorer.score_single_journal("J001", journal_text, pred, gold)

        assert score.num_predicted == 2
        assert score.num_gold == 1
        assert score.num_matched == 1
        assert score.precision == 0.5  # 1 TP / 2 predicted
        assert score.recall == 1.0  # 1 TP / 1 gold
        assert abs(score.f1 - 0.6667) < 0.01  # ~0.67

    def test_false_negative(self, scorer):
        """Test false negative (missed gold item)."""
        pred = PredictionOutput(
            journal_id="J001",
            items=[
                SemanticObject(
                    domain=Domain.SYMPTOM,
                    text="headache",
                    evidence_span="dull headache",
                    polarity=Polarity.PRESENT,
                    time_bucket=TimeBucket.TODAY,
                )
            ],
        )

        gold = GoldReference(
            journal_id="J001",
            items=[
                SemanticObject(
                    domain=Domain.SYMPTOM,
                    text="headache",
                    evidence_span="dull headache",
                    polarity=Polarity.PRESENT,
                    time_bucket=TimeBucket.TODAY,
                ),
                SemanticObject(
                    domain=Domain.FOOD,
                    text="coffee",
                    evidence_span="coffee",
                    polarity=Polarity.PRESENT,
                    time_bucket=TimeBucket.TODAY,
                ),
            ],
        )

        journal_text = "I had coffee and now have a dull headache"

        score = scorer.score_single_journal("J001", journal_text, pred, gold)

        assert score.num_predicted == 1
        assert score.num_gold == 2
        assert score.num_matched == 1
        assert score.precision == 1.0  # 1 TP / 1 predicted
        assert score.recall == 0.5  # 1 TP / 2 gold
        assert abs(score.f1 - 0.6667) < 0.01  # ~0.67

    def test_polarity_mismatch(self, scorer):
        """Test matched item with wrong polarity."""
        pred = PredictionOutput(
            journal_id="J001",
            items=[
                SemanticObject(
                    domain=Domain.SYMPTOM,
                    text="no headache",
                    evidence_span="No headache",
                    polarity=Polarity.PRESENT,  # Wrong!
                    time_bucket=TimeBucket.TODAY,
                )
            ],
        )

        gold = GoldReference(
            journal_id="J001",
            items=[
                SemanticObject(
                    domain=Domain.SYMPTOM,
                    text="no headache",
                    evidence_span="No headache",
                    polarity=Polarity.ABSENT,  # Correct
                    time_bucket=TimeBucket.TODAY,
                )
            ],
        )

        journal_text = "No headache today"

        score = scorer.score_single_journal("J001", journal_text, pred, gold)

        assert score.num_matched == 1  # Items matched on evidence
        assert score.polarity_accuracy == 0.0  # But polarity is wrong


class TestAggregation:
    """Test score aggregation across journals."""

    def test_aggregate_multiple_journals(self, scorer):
        """Test aggregation over multiple journals."""
        from ashwam_eval.schema import JournalScore, MatchResult

        scores = [
            JournalScore(
                journal_id="J001",
                num_predicted=2,
                num_gold=2,
                num_matched=2,
                precision=1.0,
                recall=1.0,
                f1=1.0,
                polarity_accuracy=1.0,
                time_bucket_accuracy=1.0,
                evidence_coverage=1.0,
                matches=[],
            ),
            JournalScore(
                journal_id="J002",
                num_predicted=3,
                num_gold=2,
                num_matched=2,
                precision=0.667,
                recall=1.0,
                f1=0.8,
                polarity_accuracy=0.5,
                time_bucket_accuracy=1.0,
                evidence_coverage=1.0,
                matches=[],
            ),
        ]

        summary = scorer.aggregate_scores(scores)

        assert summary.total_predicted == 5
        assert summary.total_gold == 4
        assert summary.total_matched == 4
        assert summary.num_journals == 2

        # Overall precision: 4 / 5 = 0.8
        assert abs(summary.overall["precision"] - 0.8) < 0.01

        # Overall recall: 4 / 4 = 1.0
        assert summary.overall["recall"] == 1.0

    def test_empty_aggregation(self, scorer):
        """Test aggregation with no scores."""
        summary = scorer.aggregate_scores([])

        assert summary.total_predicted == 0
        assert summary.total_gold == 0
        assert summary.total_matched == 0
        assert summary.num_journals == 0
