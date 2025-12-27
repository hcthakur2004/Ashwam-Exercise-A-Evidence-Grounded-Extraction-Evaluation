"""Tests for schema validation."""

import pytest
from pydantic import ValidationError

from ashwam_eval.schema import (
    Bucket,
    Domain,
    GoldReference,
    Journal,
    Polarity,
    PredictionOutput,
    SemanticObject,
    TimeBucket,
)


class TestSemanticObject:
    """Test SemanticObject validation."""

    def test_valid_object(self):
        """Test creating a valid semantic object."""
        obj = SemanticObject(
            domain=Domain.SYMPTOM,
            text="headache",
            evidence_span="dull headache",
            polarity=Polarity.PRESENT,
            intensity_bucket=Bucket.MEDIUM,
            time_bucket=TimeBucket.TODAY,
            confidence=0.85,
        )

        assert obj.domain == Domain.SYMPTOM
        assert obj.text == "headache"
        assert obj.evidence_span == "dull headache"
        assert obj.polarity == Polarity.PRESENT
        assert obj.intensity_bucket == Bucket.MEDIUM
        assert obj.time_bucket == TimeBucket.TODAY
        assert obj.confidence == 0.85

    def test_missing_required_fields(self):
        """Test that required fields are enforced."""
        with pytest.raises(ValidationError):
            # Missing evidence_span (which is required)
            SemanticObject(
                domain=Domain.SYMPTOM,
                evidence_span="",  # Empty not allowed
                polarity=Polarity.PRESENT,
                time_bucket=TimeBucket.TODAY,
            )

    def test_optional_text(self):
        """Test that text field is optional (for gold references)."""
        obj = SemanticObject(
            domain=Domain.SYMPTOM,
            evidence_span="dull headache",
            polarity=Polarity.PRESENT,
            time_bucket=TimeBucket.TODAY,
        )
        assert obj.text is None

    def test_invalid_confidence(self):
        """Test that confidence must be in [0, 1]."""
        with pytest.raises(ValidationError):
            SemanticObject(
                domain=Domain.SYMPTOM,
                text="headache",
                evidence_span="dull headache",
                polarity=Polarity.PRESENT,
                time_bucket=TimeBucket.TODAY,
                confidence=1.5,  # Too high
            )

    def test_optional_buckets(self):
        """Test that buckets are optional."""
        obj = SemanticObject(
            domain=Domain.SYMPTOM,
            text="headache",
            evidence_span="dull headache",
            polarity=Polarity.PRESENT,
            time_bucket=TimeBucket.TODAY,
            # No buckets specified
        )

        assert obj.intensity_bucket is None
        assert obj.arousal_bucket is None


class TestJournal:
    """Test Journal validation."""

    def test_valid_journal(self):
        """Test creating a valid journal."""
        journal = Journal(
            journal_id="J001",
            created_at="2025-12-10T21:35:00+11:00",
            text="I have a headache today",
            lang_hint="en",
        )

        assert journal.journal_id == "J001"
        assert journal.text == "I have a headache today"
        assert journal.lang_hint == "en"

    def test_missing_text(self):
        """Test that text is required."""
        with pytest.raises(ValidationError):
            Journal(
                journal_id="J001",
                created_at="2025-12-10T21:35:00+11:00",
                # Missing text
            )

    def test_empty_text(self):
        """Test that empty text is rejected."""
        with pytest.raises(ValidationError):
            Journal(
                journal_id="J001",
                created_at="2025-12-10T21:35:00+11:00",
                text="",  # Empty string
            )


class TestPredictionOutput:
    """Test PredictionOutput validation."""

    def test_valid_prediction(self):
        """Test creating a valid prediction output."""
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

        assert pred.journal_id == "J001"
        assert len(pred.items) == 1

    def test_empty_items(self):
        """Test that items can be empty list."""
        pred = PredictionOutput(
            journal_id="J001",
            items=[],
        )

        assert pred.journal_id == "J001"
        assert len(pred.items) == 0


class TestGoldReference:
    """Test GoldReference validation."""

    def test_valid_gold(self):
        """Test creating a valid gold reference."""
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

        assert gold.journal_id == "J001"
        assert len(gold.items) == 1


class TestEnums:
    """Test enum values."""

    def test_domain_values(self):
        """Test Domain enum values."""
        assert Domain.SYMPTOM.value == "symptom"
        assert Domain.FOOD.value == "food"
        assert Domain.EMOTION.value == "emotion"
        assert Domain.MIND.value == "mind"

    def test_polarity_values(self):
        """Test Polarity enum values."""
        assert Polarity.PRESENT.value == "present"
        assert Polarity.ABSENT.value == "absent"
        assert Polarity.UNCERTAIN.value == "uncertain"

    def test_bucket_values(self):
        """Test Bucket enum values."""
        assert Bucket.LOW.value == "low"
        assert Bucket.MEDIUM.value == "medium"
        assert Bucket.HIGH.value == "high"
        assert Bucket.UNKNOWN.value == "unknown"

    def test_time_bucket_values(self):
        """Test TimeBucket enum values."""
        assert TimeBucket.TODAY.value == "today"
        assert TimeBucket.LAST_NIGHT.value == "last_night"
        assert TimeBucket.PAST_WEEK.value == "past_week"
        assert TimeBucket.UNKNOWN.value == "unknown"
