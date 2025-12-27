"""
Ashwam Exercise A: Evidence-Grounded Extraction & Evaluation

A production-grade evaluation pipeline for non-canonical extraction
from journaling data.
"""

__version__ = "1.0.0"
__author__ = "Ashwam ML/AI Candidate"

from .schema import (
    Journal,
    SemanticObject,
    PredictionOutput,
    GoldReference,
    Domain,
    Polarity,
    Bucket,
    TimeBucket,
)
from .scorer import EvaluationScorer
from .matcher import EvidenceMatcher

__all__ = [
    "Journal",
    "SemanticObject",
    "PredictionOutput",
    "GoldReference",
    "Domain",
    "Polarity",
    "Bucket",
    "TimeBucket",
    "EvaluationScorer",
    "EvidenceMatcher",
]
