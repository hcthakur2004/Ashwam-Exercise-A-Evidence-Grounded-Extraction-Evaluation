"""
Evidence-based matcher for comparing predicted and gold semantic objects.

Uses character n-gram Jaccard similarity to match items without
relying on canonical labels.
"""

from typing import List, Optional, Set, Tuple

from .schema import SemanticObject


class EvidenceMatcher:
    """
    Matches predicted semantic objects to gold objects using evidence overlap.

    Matching strategy:
    1. Filter by domain (only compare same-domain items)
    2. Calculate evidence overlap using character n-grams
    3. Apply threshold for valid matches
    4. Greedy assignment (best matches first)
    """

    def __init__(self, overlap_threshold: float = 0.5, ngram_size: int = 3):
        """
        Initialize matcher.

        Args:
            overlap_threshold: Minimum Jaccard similarity for valid match (0-1)
            ngram_size: Size of character n-grams for similarity calculation
        """
        self.overlap_threshold = overlap_threshold
        self.ngram_size = ngram_size

    def calculate_ngram_overlap(
        self, span1: str, span2: str
    ) -> float:
        """
        Calculate Jaccard similarity on character n-grams.

        Args:
            span1: First evidence span
            span2: Second evidence span

        Returns:
            Jaccard similarity score (0-1)

        Example:
            >>> matcher = EvidenceMatcher()
            >>> matcher.calculate_ngram_overlap("headache", "head pain")
            0.23  # Low overlap, different concepts
            >>> matcher.calculate_ngram_overlap("dull headache", "dull headache behind eyes")
            0.72  # High overlap, related concepts
        """
        # Normalize: lowercase and strip
        span1 = span1.lower().strip()
        span2 = span2.lower().strip()

        # Handle edge cases
        if not span1 or not span2:
            return 0.0
        if span1 == span2:
            return 1.0

        # Generate character n-grams
        ngrams1 = self._generate_ngrams(span1)
        ngrams2 = self._generate_ngrams(span2)

        if not ngrams1 or not ngrams2:
            # Fallback: exact substring check
            if span1 in span2 or span2 in span1:
                return 0.8  # High but not perfect
            return 0.0

        # Calculate Jaccard similarity
        intersection = len(ngrams1 & ngrams2)
        union = len(ngrams1 | ngrams2)

        if union == 0:
            return 0.0

        return intersection / union

    def _generate_ngrams(self, text: str) -> Set[str]:
        """
        Generate character n-grams from text.

        Args:
            text: Input text

        Returns:
            Set of n-grams

        Example:
            >>> matcher = EvidenceMatcher(ngram_size=3)
            >>> matcher._generate_ngrams("abc")
            {'abc'}
            >>> matcher._generate_ngrams("abcd")
            {'abc', 'bcd'}
        """
        if len(text) < self.ngram_size:
            return {text}

        ngrams = set()
        for i in range(len(text) - self.ngram_size + 1):
            ngrams.add(text[i : i + self.ngram_size])
        return ngrams

    def find_best_match(
        self,
        pred_item: SemanticObject,
        gold_items: List[SemanticObject],
        used_indices: Set[int],
    ) -> Tuple[Optional[int], float]:
        """
        Find best matching gold item for a predicted item.

        Args:
            pred_item: Predicted semantic object
            gold_items: List of gold semantic objects
            used_indices: Set of already-matched gold indices

        Returns:
            Tuple of (best_gold_index, overlap_score)
            Returns (None, 0.0) if no valid match found
        """
        best_idx = None
        best_overlap = 0.0

        for idx, gold_item in enumerate(gold_items):
            # Skip already matched items
            if idx in used_indices:
                continue

            # Only match same domain
            if pred_item.domain != gold_item.domain:
                continue

            # Calculate overlap
            overlap = self.calculate_ngram_overlap(
                pred_item.evidence_span, gold_item.evidence_span
            )

            # Track best match
            if overlap >= self.overlap_threshold and overlap > best_overlap:
                best_overlap = overlap
                best_idx = idx

        return best_idx, best_overlap

    def match_items(
        self,
        pred_items: List[SemanticObject],
        gold_items: List[SemanticObject],
    ) -> Tuple[List[Tuple[int, int, float]], List[int], List[int]]:
        """
        Match predicted items to gold items using greedy assignment.

        Args:
            pred_items: List of predicted semantic objects
            gold_items: List of gold semantic objects

        Returns:
            Tuple of:
            - matches: List of (pred_idx, gold_idx, overlap_score)
            - unmatched_pred: List of predicted indices with no match (FP)
            - unmatched_gold: List of gold indices with no match (FN)

        Example:
            >>> pred = [SemanticObject(domain="symptom", evidence_span="headache", ...)]
            >>> gold = [SemanticObject(domain="symptom", evidence_span="dull headache", ...)]
            >>> matches, fp, fn = matcher.match_items(pred, gold)
            >>> len(matches)  # 1 match found
            1
        """
        matches = []
        used_gold = set()

        # Greedy matching: process predictions in order
        for pred_idx, pred_item in enumerate(pred_items):
            gold_idx, overlap = self.find_best_match(
                pred_item, gold_items, used_gold
            )

            if gold_idx is not None:
                matches.append((pred_idx, gold_idx, overlap))
                used_gold.add(gold_idx)

        # Identify unmatched items
        unmatched_pred = [
            i for i in range(len(pred_items)) if i not in {m[0] for m in matches}
        ]
        unmatched_gold = [
            i for i in range(len(gold_items)) if i not in used_gold
        ]

        return matches, unmatched_pred, unmatched_gold

    def check_bucket_match(
        self,
        pred_bucket: Optional[str],
        gold_bucket: Optional[str],
    ) -> bool:
        """
        Check if two bucket values match.

        Args:
            pred_bucket: Predicted bucket value
            gold_bucket: Gold bucket value

        Returns:
            True if buckets match exactly, False otherwise

        Note:
            'unknown' is treated as a valid bucket but will not match
            other specific values. This is conservative scoring.
        """
        if pred_bucket is None or gold_bucket is None:
            return False

        # Exact match required
        return pred_bucket == gold_bucket
