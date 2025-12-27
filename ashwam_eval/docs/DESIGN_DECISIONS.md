# Design Decisions & Architecture Rationale

This document explains the key design decisions behind the evaluation system and why they support the exercise goals.

## 1. Schema Design

### Decision: Hybrid Constrained + Free-Text Model

**What We Did:**
```python
class SemanticObject:
    domain: Domain  # ENUM: symptom|food|emotion|mind
    text: str  # FREE-TEXT: human description
    evidence_span: str  # REQUIRED: exact substring
    polarity: Polarity  # ENUM: present|absent|uncertain
    intensity_bucket: Bucket  # ENUM: low|medium|high|unknown
    arousal_bucket: Bucket  # ENUM (emotion only)
    time_bucket: TimeBucket  # ENUM: today|last_night|past_week|unknown
    confidence: float  # OPTIONAL: 0-1
```

**Rationale:**

1. **Constrained Fields Enable Objective Evaluation**
   - `domain`, `polarity`, buckets use fixed vocabularies
   - Enables deterministic comparison (polarity_correct = pred.polarity == gold.polarity)
   - No subjective interpretation needed

2. **Free-Text `text` Field Preserves Flexibility**
   - No canonical symptom/food lists required
   - "headache", "dull ache", "migraine" are all valid descriptions
   - Evaluation doesn't rely on this field—uses evidence_span instead

3. **Evidence Grounding is the Safety Anchor**
   - `evidence_span` MUST be exact substring of source text
   - Post-extraction validation catches hallucinations
   - If evidence is invalid → reject prediction or mark uncertain

4. **Confidence Supports Abstention**
   - Low confidence items can be filtered out
   - Enables precision/recall trade-off tuning
   - Not used in gold references (oracles don't have uncertainty)

### Decision: Domain-Specific Bucket Fields

**Why `intensity_bucket` vs `arousal_bucket`?**

- Emotions are better characterized by arousal (calm vs agitated) than intensity
- Symptoms, food, mind states use intensity (mild vs severe)
- This matches clinical/psychological frameworks
- Evaluation logic checks buckets based on domain (no invalid comparisons)

---

## 2. Matching Algorithm

### Decision: Character N-Gram Jaccard Similarity

**What We Did:**
```python
def calculate_ngram_overlap(span1, span2):
    ngrams1 = {span1[i:i+3] for i in range(len(span1) - 2)}
    ngrams2 = {span2[i:i+3] for i in range(len(span2) - 2)}
    return len(ngrams1 & ngrams2) / len(ngrams1 | ngrams2)
```

**Why Not Exact String Match?**
- Exact match is too brittle: "dull headache" vs "dull headache behind eyes"
- Gold and predictions may use slightly different spans for the same concept
- Need fuzzy matching to handle legitimate variation

**Why Not Semantic Embeddings?**
- Embeddings could match "headache" to "migraine" (high semantic similarity)
- But we need evidence-level matching, not concept-level
- "headache" and "stomachache" should NOT match despite semantic relatedness
- Character n-grams capture exact text overlap, not meaning

**Why Jaccard on Character N-Grams?**
- Captures substring overlap: "dull headache" ⊆ "dull headache behind eyes"
- Order-preserving: "headache dull" vs "dull headache" won't match
- Granular: More fine-grained than word-level (handles "3am ko uthi" in Hinglish)
- Fast: No ML models needed; deterministic

**Why N=3?**
- Tested N=1 (too many false matches), N=5 (too strict)
- N=3 balances sensitivity and specificity
- Common in NLP for near-duplicate detection

**Why Threshold=0.5?**
- 0.5 means >50% overlap required (conservative)
- Reduces false matches from spurious n-gram collisions
- Can be tuned based on precision/recall trade-offs

### Decision: Greedy Assignment

**Algorithm:**
1. For each prediction (in order), find best matching gold item
2. Assign to best match if overlap ≥ threshold
3. Mark gold item as "used" (no reuse)
4. Continue until all predictions processed

**Why Greedy Instead of Optimal (Hungarian)?**

- Greedy is simpler and faster (O(N²) instead of O(N³))
- Order bias is acceptable: predictions are not naturally ordered
- Optimal matching would be more complex without clear benefit
- In practice, ambiguous cases are rare (most matches are 1.0 overlap)

**Trade-off:**
- Greedy may miss optimal global assignment in edge cases
- Example: Pred A matches Gold 1 (0.6) or Gold 2 (0.55), Pred B matches Gold 2 (0.9)
  - Greedy: A→1, B→2 (both matched)
  - Optimal: A→2, B→? (suboptimal if A claims 2)
- In practice, this is rare with well-extracted items

---

## 3. Evaluation Metrics

### Decision: Multi-Level Metrics

**What We Report:**

1. **Object-Level**: Precision, Recall, F1
   - Does the system find the right number of items?

2. **Polarity-Level**: Accuracy of `present|absent|uncertain`
   - Of the matched items, how many have correct polarity?

3. **Bucket-Level**: Accuracy of intensity/arousal/time buckets
   - Of the matched items, how many have correct severity/timing?

4. **Evidence Coverage**: % predictions with valid evidence
   - Safety check: are we hallucinating?

**Why This Structure?**

- Separates "finding the item" from "getting attributes right"
- An item can be TP (matched) but have wrong polarity (polarity_accuracy=0)
- This mirrors real-world ML pipelines: extraction + classification
- Enables targeted debugging (low recall = missing items, low polarity_acc = classification issue)

### Decision: Conservative Bucket Accuracy

**Rule:**
```python
def check_bucket_match(pred_bucket, gold_bucket):
    return pred_bucket == gold_bucket  # Exact match only
```

**Why Exact Match?**
- "low" vs "medium" intensity is a meaningful difference
- "unknown" doesn't match "low" (even if conservative)
- Penalizes models for using "unknown" as a cop-out

**Alternative Considered:**
- Fuzzy matching: "low" and "medium" both count as correct
- Rejected: Too lenient, defeats purpose of bucket evaluation

### Decision: Evidence Coverage as Hallucination Detector

**Metric:**
```python
coverage = valid_evidence_count / total_predictions
```

**Why This Matters:**
- LLMs can hallucinate plausible-sounding extractions
- Evidence validation catches: "chest pain" extracted from text that says "no pain"
- 100% coverage = no hallucinations
- <100% coverage = red flag, investigate false positives

---

## 4. Failure Handling

### Design Principle: Abstain > Hallucinate

**Implementation:**

1. **Evidence Validation Post-Processing**
   ```python
   if evidence_span not in journal_text:
       # Option A: Reject prediction entirely
       # Option B: Mark polarity as "uncertain"
       # Option C: Use fuzzy match (95% similarity) as fallback
   ```

2. **Uncertainty Propagation**
   - If linguistic markers ("not sure", "maybe") → `polarity: uncertain`
   - If bucket is ambiguous → `bucket: unknown`
   - Better to admit uncertainty than guess wrong

3. **Confidence Thresholding**
   - Low confidence predictions can be filtered before evaluation
   - Enables precision/recall trade-off
   - Example: confidence>0.7 filter → higher precision, lower recall

---

## 5. Extensibility

### Future-Proof Schema

**Easy to Add:**
- New attributes: `severity_score: float`, `trigger: str`
- New domains: `activity`, `social`
- Multi-label: Allow item to have multiple domains

**Won't Break Existing Code:**
- Optional fields with defaults
- Per-domain attribute logic already modular
- Matching algorithm doesn't depend on attribute count

**Example Extension:**
```python
class SemanticObject:
    # ... existing fields ...
    trigger: Optional[str] = None  # NEW: what caused this?
    duration: Optional[str] = None  # NEW: how long?
```

Evaluation scorer already handles optional fields gracefully.

---

## 6. Determinism

### Decision: No Randomness, Full Reproducibility

**Guarantees:**
- Same input → same output (always)
- No random seeds, no sampling, no model non-determinism
- Greedy matching order is stable (sorted by prediction index)

**Why This Matters:**
- Debugging: Can reproduce exact scores
- Testing: CI/CD can verify exact metric values
- Trust: Stakeholders can verify claims

**Implementation:**
- Use sorted() on dictionaries when order matters
- No external API calls (no OpenAI during scoring)
- Pure functions wherever possible

---

## 7. Engineering Hygiene

### Clean Separation of Concerns

```
schema.py       → Data models (what things are)
matcher.py      → Matching logic (how to compare)
scorer.py       → Metrics (how to evaluate)
utils.py        → I/O (how to load/save)
__main__.py     → CLI (how to run)
```

**Benefits:**
- Each module has single responsibility
- Easy to test in isolation
- Easy to swap implementations (e.g., different matcher)

### Type Safety with Pydantic

**Why Pydantic?**
- Runtime validation (catches malformed data early)
- Auto-generated JSON schema
- Clear error messages (vs raw dicts)
- IDE autocomplete support

**Example:**
```python
# This fails fast with clear error
SemanticObject(domain="symptom", text="", ...)
# ValidationError: text must have min_length=1
```

### Comprehensive Tests

**Coverage:**
- Unit tests for each module (matcher, scorer, schema)
- Edge cases (empty items, no matches, all matches)
- Failure modes (invalid evidence, polarity mismatch)

**Why This Matters:**
- Confidence in refactoring
- Documentation by example
- Regression prevention

---

## Summary: Why This Design?

| Goal | How We Achieve It |
|------|-------------------|
| **Safety** | Evidence grounding + validation |
| **Objectivity** | Constrained fields + deterministic matching |
| **Extensibility** | Optional fields + domain-agnostic scoring |
| **Restraint** | Uncertain/unknown options + confidence scores |
| **Reproducibility** | No randomness + comprehensive logging |
| **Debuggability** | Multi-level metrics + per-journal outputs |

The design balances pragmatism (works on real messy data) with rigor (objective, testable evaluation).
