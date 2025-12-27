"""Tests for the evidence matcher."""

import pytest

from ashwam_eval.matcher import EvidenceMatcher
from ashwam_eval.schema import Domain, Polarity, SemanticObject, TimeBucket


@pytest.fixture
def matcher():
    """Create a matcher with default settings."""
    return EvidenceMatcher(overlap_threshold=0.5, ngram_size=3)


class TestNgramGeneration:
    """Test character n-gram generation."""

    def test_basic_ngrams(self, matcher):
        """Test basic n-gram generation."""
        ngrams = matcher._generate_ngrams("abc")
        assert ngrams == {"abc"}

    def test_longer_text(self, matcher):
        """Test n-grams from longer text."""
        ngrams = matcher._generate_ngrams("abcd")
        assert "abc" in ngrams
        assert "bcd" in ngrams
        assert len(ngrams) == 2

    def test_short_text(self, matcher):
        """Test text shorter than n-gram size."""
        ngrams = matcher._generate_ngrams("ab")
        assert ngrams == {"ab"}


class TestOverlapCalculation:
    """Test evidence overlap calculation."""

    def test_exact_match(self, matcher):
        """Test identical spans."""
        overlap = matcher.calculate_ngram_overlap("headache", "headache")
        assert overlap == 1.0

    def test_no_overlap(self, matcher):
        """Test completely different spans."""
        overlap = matcher.calculate_ngram_overlap("headache", "stomach")
        assert overlap < 0.3

    def test_partial_overlap(self, matcher):
        """Test partially overlapping spans."""
        overlap = matcher.calculate_ngram_overlap(
            "dull headache", "dull headache behind my eyes"
        )
        assert overlap > 0.4  # Moderate overlap due to shared prefix

    def test_substring(self, matcher):
        """Test when one span is substring of another."""
        overlap = matcher.calculate_ngram_overlap("headache", "dull headache")
        assert overlap > 0.5  # Should have high overlap

    def test_case_insensitive(self, matcher):
        """Test case insensitivity."""
        overlap = matcher.calculate_ngram_overlap("Headache", "headache")
        assert overlap == 1.0

    def test_empty_spans(self, matcher):
        """Test empty spans."""
        assert matcher.calculate_ngram_overlap("", "") == 0.0
        assert matcher.calculate_ngram_overlap("test", "") == 0.0
        assert matcher.calculate_ngram_overlap("", "test") == 0.0


class TestMatching:
    """Test item matching logic."""

    def test_domain_filter(self, matcher):
        """Test that only same-domain items are matched."""
        pred = SemanticObject(
            domain=Domain.SYMPTOM,
            text="headache",
            evidence_span="dull headache",
            polarity=Polarity.PRESENT,
            time_bucket=TimeBucket.TODAY,
        )

        gold_symptom = SemanticObject(
            domain=Domain.SYMPTOM,
            text="headache",
            evidence_span="dull headache behind",  # More overlap with "dull headache"
            polarity=Polarity.PRESENT,
            time_bucket=TimeBucket.TODAY,
        )

        gold_food = SemanticObject(
            domain=Domain.FOOD,
            text="food",
            evidence_span="headache",  # Same span but different domain
            polarity=Polarity.PRESENT,
            time_bucket=TimeBucket.TODAY,
        )

        # Should match symptom, not food
        idx, overlap = matcher.find_best_match(pred, [gold_symptom, gold_food], set())
        assert idx == 0  # First item (symptom)
        assert overlap > 0.5

    def test_greedy_assignment(self, matcher):
        """Test greedy matching algorithm."""
        pred1 = SemanticObject(
            domain=Domain.SYMPTOM,
            text="headache",
            evidence_span="dull headache",
            polarity=Polarity.PRESENT,
            time_bucket=TimeBucket.TODAY,
        )

        pred2 = SemanticObject(
            domain=Domain.SYMPTOM,
            text="headache",
            evidence_span="dull headache behind my eyes",
            polarity=Polarity.PRESENT,
            time_bucket=TimeBucket.TODAY,
        )

        gold = SemanticObject(
            domain=Domain.SYMPTOM,
            text="headache",
            evidence_span="dull headache",
            polarity=Polarity.PRESENT,
            time_bucket=TimeBucket.TODAY,
        )

        # Both predictions should try to match the same gold
        # Only first one should succeed
        matches, fp, fn = matcher.match_items([pred1, pred2], [gold])

        assert len(matches) == 1
        assert matches[0][0] == 0  # First prediction matched
        assert len(fp) == 1  # Second prediction is FP
        assert fp[0] == 1  # Index of second prediction

    def test_no_match_below_threshold(self, matcher):
        """Test that low overlap doesn't create match."""
        pred = SemanticObject(
            domain=Domain.SYMPTOM,
            text="headache",
            evidence_span="headache",
            polarity=Polarity.PRESENT,
            time_bucket=TimeBucket.TODAY,
        )

        gold = SemanticObject(
            domain=Domain.SYMPTOM,
            text="stomachache",
            evidence_span="stomach pain",
            polarity=Polarity.PRESENT,
            time_bucket=TimeBucket.TODAY,
        )

        matches, fp, fn = matcher.match_items([pred], [gold])

        assert len(matches) == 0
        assert len(fp) == 1  # Prediction is FP
        assert len(fn) == 1  # Gold is FN


class TestBucketMatching:
    """Test bucket matching logic."""

    def test_exact_match(self, matcher):
        """Test exact bucket match."""
        assert matcher.check_bucket_match("low", "low") is True
        assert matcher.check_bucket_match("medium", "medium") is True

    def test_mismatch(self, matcher):
        """Test bucket mismatch."""
        assert matcher.check_bucket_match("low", "high") is False
        assert matcher.check_bucket_match("medium", "low") is False

    def test_unknown_handling(self, matcher):
        """Test handling of unknown buckets."""
        assert matcher.check_bucket_match("unknown", "unknown") is True
        assert matcher.check_bucket_match("unknown", "low") is False
        assert matcher.check_bucket_match("low", "unknown") is False

    def test_none_handling(self, matcher):
        """Test handling of None values."""
        assert matcher.check_bucket_match(None, None) is False
        assert matcher.check_bucket_match(None, "low") is False
        assert matcher.check_bucket_match("low", None) is False
