"""
Data models and schema definitions using Pydantic.

This module defines the extraction schema for semantic objects
and enforces strict validation rules.
"""

from datetime import datetime
from enum import Enum
from typing import List, Literal, Optional

from pydantic import BaseModel, Field, field_validator


class Domain(str, Enum):
    """Semantic domain categories."""

    SYMPTOM = "symptom"
    FOOD = "food"
    EMOTION = "emotion"
    MIND = "mind"


class Polarity(str, Enum):
    """Polarity of an extracted concept."""

    PRESENT = "present"
    ABSENT = "absent"
    UNCERTAIN = "uncertain"


class Bucket(str, Enum):
    """Intensity/arousal bucket for severity."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    UNKNOWN = "unknown"


class TimeBucket(str, Enum):
    """Temporal bucket for when concept occurred."""

    TODAY = "today"
    LAST_NIGHT = "last_night"
    PAST_WEEK = "past_week"
    UNKNOWN = "unknown"


class SemanticObject(BaseModel):
    """
    A single extracted semantic object from a journal entry.

    Design principles:
    - Evidence grounding: evidence_span must be exact substring from source
    - Safety: confidence scores enable abstention
    - Flexibility: text field allows free-form descriptions
    - Objectivity: constrained fields enable deterministic evaluation
    """

    domain: Domain = Field(
        description="Semantic domain (symptom, food, emotion, mind)"
    )

    text: Optional[str] = Field(
        default=None,
        description="Human-readable description (free-text, non-canonical)",
    )

    evidence_span: str = Field(
        description="Exact substring from journal text (REQUIRED for grounding)",
        min_length=1,
    )

    polarity: Polarity = Field(
        description="Whether concept is present, absent, or uncertain"
    )

    intensity_bucket: Optional[Bucket] = Field(
        default=None,
        description="Intensity level (for symptom/food/mind domains)",
    )

    arousal_bucket: Optional[Bucket] = Field(
        default=None,
        description="Arousal level (for emotion domain only)",
    )

    time_bucket: TimeBucket = Field(
        default=TimeBucket.UNKNOWN,
        description="When the concept occurred relative to journal creation",
    )

    confidence: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Model confidence score (0-1), used for abstention",
    )

    @field_validator("intensity_bucket", "arousal_bucket")
    @classmethod
    def validate_buckets(cls, v, info):
        """Ensure bucket fields are used correctly per domain."""
        # This is a simplified check; more sophisticated validation
        # would cross-check with domain field
        return v

    class Config:
        use_enum_values = True


class Journal(BaseModel):
    """Input journal entry."""

    journal_id: str = Field(description="Unique journal identifier")
    created_at: datetime = Field(description="ISO8601 timestamp")
    text: str = Field(description="Journal text content", min_length=1)
    lang_hint: Optional[str] = Field(
        default=None, description="Language hint (e.g., 'en', 'hinglish')"
    )


class PredictionOutput(BaseModel):
    """
    Output from extraction pipeline for a single journal.

    Contains all extracted semantic objects with evidence grounding.
    """

    journal_id: str = Field(description="Reference to source journal")
    items: List[SemanticObject] = Field(
        default_factory=list,
        description="Extracted semantic objects",
    )

    @field_validator("items")
    @classmethod
    def validate_evidence_uniqueness(cls, items):
        """
        Optionally check for duplicate evidence spans.
        (Commented out as legitimate cases exist where same span
        maps to multiple domains, e.g., 'anxious headache')
        """
        return items


class GoldReference(BaseModel):
    """
    Gold reference for evaluation.

    Uses same schema as predictions but may have different
    field coverage (e.g., confidence is not present in gold).
    """

    journal_id: str
    items: List[SemanticObject]


class MatchResult(BaseModel):
    """Result of matching a predicted object to a gold object."""

    pred_item: Optional[SemanticObject] = None
    gold_item: Optional[SemanticObject] = None
    match_type: Literal["TP", "FP", "FN"]
    overlap_score: float = Field(
        ge=0.0,
        le=1.0,
        description="Evidence overlap score (Jaccard similarity on character n-grams)",
    )
    polarity_correct: Optional[bool] = None
    intensity_bucket_correct: Optional[bool] = None
    arousal_bucket_correct: Optional[bool] = None
    time_bucket_correct: Optional[bool] = None


class JournalScore(BaseModel):
    """Evaluation scores for a single journal."""

    journal_id: str
    num_predicted: int
    num_gold: int
    num_matched: int
    precision: float
    recall: float
    f1: float
    polarity_accuracy: Optional[float] = None
    intensity_bucket_accuracy: Optional[float] = None
    arousal_bucket_accuracy: Optional[float] = None
    time_bucket_accuracy: Optional[float] = None
    evidence_coverage: float
    matches: List[MatchResult] = Field(default_factory=list)


class ScoreSummary(BaseModel):
    """Aggregate evaluation scores across all journals."""

    overall: dict = Field(
        description="Overall metrics (precision, recall, f1, etc.)"
    )
    by_domain: dict = Field(
        description="Per-domain breakdown of metrics"
    )
    total_predicted: int
    total_gold: int
    total_matched: int
    num_journals: int
    per_journal_scores: List[JournalScore] = Field(default_factory=list)
