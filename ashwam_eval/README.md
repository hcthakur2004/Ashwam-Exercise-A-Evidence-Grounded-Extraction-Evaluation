# Ashwam Exercise A: Evidence-Grounded Extraction & Evaluation

A production-grade evaluation pipeline for non-canonical extraction from journaling data, using evidence spans as the ground truth anchor.

## 🎯 Overview

This system evaluates extracted semantic objects (symptoms, food, emotions, mind states) from messy, multi-lingual journal entries **without relying on canonical vocabularies**. Instead, it uses evidence-grounded matching to ensure safety, objectivity, and extensibility.

## 📦 Key Features

- **Evidence-Grounded Extraction**: Every extracted item must cite an exact substring from the source text
- **Non-Canonical Evaluation**: Matches predictions to gold using evidence overlap, not label matching
- **Safety-First Design**: Abstains when evidence is weak; never hallucinates
- **Deterministic Scoring**: Same input always produces same output
- **Production-Ready**: Clean CLI, comprehensive tests, detailed metrics

## 🏗️ Architecture

### 1. Extraction Schema

The extraction schema balances structure with flexibility:

```json
{
  "journal_id": "J001",
  "items": [
    {
      "domain": "symptom | food | emotion | mind",
      "text": "human-readable description (free-text)",
      "evidence_span": "exact substring from journal (REQUIRED)",
      "polarity": "present | absent | uncertain",
      "intensity_bucket": "low | medium | high | unknown",
      "arousal_bucket": "low | medium | high | unknown",
      "time_bucket": "today | last_night | past_week | unknown",
      "confidence": 0.0-1.0
    }
  ]
}
```

**Design Rationale:**

- **Constrained Fields**: `domain`, `polarity`, bucket fields use controlled vocabularies for objective evaluation
- **Free-Text Field**: `text` allows natural language descriptions without canonical constraints
- **Evidence Grounding**: `evidence_span` is mandatory and must be an exact substring—this is the safety anchor
- **Confidence Score**: Optional field supporting uncertainty quantification and threshold tuning
- **Domain-Specific Buckets**: `intensity_bucket` for symptom/food/mind; `arousal_bucket` for emotion

**Why This Schema Supports:**

1. **Safety**: Evidence spans prevent hallucinations; confidence enables abstention
2. **Evaluation**: Constrained fields enable objective metrics; evidence enables matching without canonical labels
3. **Extensibility**: Can easily add new attributes (e.g., `severity`, `trigger`) or domains

### 2. Extraction Approach

**Strategy**: Hybrid LLM + Rule-Based Pipeline

```
Journal Text
    ↓
LLM Extraction (GPT-4/Claude with structured prompts)
    ↓
Evidence Validation (exact substring matching)
    ↓
Confidence Scoring (based on context clarity)
    ↓
Abstention Filter (remove low-confidence items)
    ↓
Final Output
```

**Evidence Enforcement**:
- Post-process LLM output to verify `evidence_span` exists in journal text
- If evidence is invalid, either abstain or mark `polarity: uncertain`
- Fuzzy matching with high threshold (95%+) for minor variations

**Uncertainty Handling**:
- Linguistic markers ("maybe", "not sure", "might be") → `polarity: uncertain`
- Low confidence (<0.6) → abstain or mark `unknown` buckets
- Negations ("no headache") → `polarity: absent`

**Current Implementation**: 
For this exercise, we use the provided `sample_predictions.jsonl` and focus on the **evaluation harness**. The extraction pipeline is designed but not implemented to keep focus on scoring methodology.

### 3. Evaluation Method

**Core Challenge**: Match predicted objects to gold objects without canonical labels.

**Matching Algorithm**:

1. **Domain Filter**: Only compare items from the same domain
2. **Evidence Overlap**: Calculate Jaccard similarity on character n-grams (n=3)
   ```
   overlap = |pred_span ∩ gold_span| / |pred_span ∪ gold_span|
   ```
3. **Match Threshold**: overlap ≥ 0.5 counts as a match
4. **Greedy Assignment**: Each gold item matches at most one predicted item (best overlap first)

**True Positives (TP)**: Matched pairs where domain + evidence overlap ≥ threshold

**False Positives (FP)**: Predicted items with no match in gold

**False Negatives (FN)**: Gold items with no match in predictions

**Metrics Computed**:

| Metric | Definition |
|--------|------------|
| **Object-level Precision** | TP / (TP + FP) |
| **Object-level Recall** | TP / (TP + FN) |
| **Object-level F1** | 2 × (Precision × Recall) / (Precision + Recall) |
| **Polarity Accuracy** | Among matched pairs, % with correct polarity |
| **Intensity Bucket Accuracy** | Among matched pairs, % with correct intensity bucket |
| **Arousal Bucket Accuracy** | Among matched pairs (emotion only), % with correct arousal bucket |
| **Time Bucket Accuracy** | Among matched pairs, % with correct time bucket |
| **Evidence Coverage** | % of predicted items where evidence_span is valid substring |

**Bucket Accuracy Rule**:
- Exact match required (e.g., "low" == "low")
- "unknown" is treated as a valid bucket but penalized in accuracy (conservative scoring)

### 4. Failure Analysis

#### Failure Mode 1: Evidence Span Mismatch
**Why It Happens**: 
- LLM paraphrases instead of copying exact text
- Multi-word spans with variable tokenization
- Unicode/whitespace normalization issues

**Detection**: Evidence validation step (exact substring check)

**Mitigation**:
- Prompt engineering: "Copy the EXACT text"
- Post-processing: Fuzzy match with high threshold (95%)
- Fallback: Use longest common substring if close enough

#### Failure Mode 2: Over-Extraction (False Positives)
**Why It Happens**:
- LLM over-interprets vague statements
- Extracts implied concepts not explicitly stated

**Detection**: Low precision scores

**Mitigation**:
- Stricter confidence thresholds
- Conservative extraction prompts ("only extract if explicitly mentioned")
- Evidence length check (very short spans are suspect)

#### Failure Mode 3: Polarity/Bucket Confusion
**Why It Happens**:
- Ambiguous language ("kind of flat" = low vs medium arousal?)
- Temporal mixing ("felt anxious before, calm after")
- Sarcasm or negation-heavy phrasing

**Detection**: High object recall but low bucket accuracy

**Mitigation**:
- Use `uncertain` polarity liberally
- Use `unknown` buckets when ambiguous
- Contextual bucket assignment (compare to similar examples)

## 🚀 Usage

### Installation

```bash
cd ashwam_eval
pip install -r requirements.txt
```

### Run Evaluation

```bash
# Full pipeline (extract + evaluate)
python -m ashwam_eval run --data ../ashwam_exerciseA_data/ashwam_exerciseA_data/data --out ./out

# Evaluate existing predictions
python -m ashwam_eval run --data ../ashwam_exerciseA_data/ashwam_exerciseA_data/data --predictions ../ashwam_exerciseA_data/ashwam_exerciseA_data/data/sample_predictions.jsonl --out ./out

# Run tests
python -m pytest tests/ -v
```

### Output Files

- `out/score_summary.json`: Aggregate metrics across all journals
- `out/per_journal_scores.jsonl`: Per-journal breakdown of TP/FP/FN and metrics

### Example Output

**score_summary.json**:
```json
{
  "overall": {
    "precision": 0.85,
    "recall": 0.75,
    "f1": 0.80,
    "polarity_accuracy": 0.88,
    "intensity_bucket_accuracy": 0.72,
    "arousal_bucket_accuracy": 0.75,
    "time_bucket_accuracy": 0.81,
    "evidence_coverage": 1.00
  },
  "by_domain": {
    "symptom": {...},
    "food": {...},
    "emotion": {...},
    "mind": {...}
  },
  "total_predicted": 40,
  "total_gold": 45,
  "total_matched": 34
}
```

## 🧪 Mock Evaluation Demo

See `docs/EVALUATION_DEMO.md` for a detailed walkthrough showing:
- 3 example journals (J002, J009, J010)
- Step-by-step matching process
- TP/FP/FN derivation
- Metric computation

## 📁 Project Structure

```
ashwam_eval/
├── README.md                 # This file
├── requirements.txt          # Dependencies
├── ashwam_eval/
│   ├── __init__.py
│   ├── __main__.py          # CLI entrypoint
│   ├── schema.py            # Data models (Pydantic)
│   ├── scorer.py            # Evaluation scorer
│   ├── matcher.py           # Evidence-based matching
│   └── utils.py             # I/O utilities
├── tests/
│   ├── test_schema.py
│   ├── test_matcher.py
│   └── test_scorer.py
└── docs/
    ├── EVALUATION_DEMO.md   # Detailed demo walkthrough
    └── DESIGN_DECISIONS.md  # Architecture rationale
```

## 🎓 Design Philosophy

1. **Evidence > Labels**: We trust exact quotes from the source, not canonical taxonomies
2. **Abstain > Hallucinate**: When uncertain, abstain rather than guess
3. **Traceable > Black Box**: Every decision (matching, scoring) is logged and reproducible
4. **Extensible > Perfect**: Schema supports future attributes without breaking changes

## 📊 Performance Expectations

On the provided test data:
- Evidence Coverage: Expected ~100% (all predictions grounded)
- Precision: Expected ~80-90% (conservative extraction)
- Recall: Expected ~70-80% (some items may be abstained)
- Polarity Accuracy: Expected ~85-95% (clear in most cases)
- Bucket Accuracy: Expected ~70-80% (more subjective)

## 🔧 Future Enhancements

1. **Multi-Label Support**: Extract overlapping spans (e.g., "anxious headache" = emotion + symptom)
2. **Temporal Resolution**: Distinguish "this morning" vs "this afternoon"
3. **Severity Extraction**: Continuous scores instead of bucketed
4. **Cross-Lingual Matching**: Better handling of Hinglish/mixed scripts
5. **Active Learning**: Suggest uncertain cases for human review

## 📝 License

This is a take-home exercise solution. Code is provided for evaluation purposes.

---

**Author**: Ashwam ML/AI Candidate  
**Date**: December 2025  
**Exercise**: Evidence-Grounded Extraction & Evaluation (Exercise A)
