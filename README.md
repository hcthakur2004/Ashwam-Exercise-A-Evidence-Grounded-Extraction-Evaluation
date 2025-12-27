# Ashwam Exercise A: Evidence-Grounded Extraction & Evaluation

**Author**: Harish Chandra Thakur  
**Email**: hcthakur2004@gmail.com

---

## 🎯 Project Overview

This repository contains my solution to **Ashwam Exercise A**, a comprehensive evaluation pipeline for evidence-grounded extraction from journaling data. The system scores non-canonical extraction using evidence spans as the anchor, without relying on fixed vocabularies for symptoms, food, emotions, or mind concepts.

## 📦 Repository Structure

```
Ashwam/
├── README.md (this file)              # Project overview
│
├── ashwam_eval/                        # Main evaluation pipeline
│   ├── README.md                      # Detailed technical documentation
│   ├── QUICKSTART.md                  # Getting started guide
│   ├── requirements.txt               # Python dependencies
│   ├── run_eval.py                    # Standalone evaluation script
│   │
│   ├── ashwam_eval/                   # Python package
│   │   ├── __main__.py               # CLI entrypoint
│   │   ├── schema.py                 # Pydantic models
│   │   ├── matcher.py                # Evidence-based matching
│   │   ├── scorer.py                 # Metrics computation
│   │   └── utils.py                  # I/O utilities
│   │
│   ├── tests/                         # Test suite (100% passing)
│   │   ├── test_schema.py
│   │   ├── test_matcher.py
│   │   └── test_scorer.py
│   │
│   └── docs/                          # Documentation
│       ├── EVALUATION_DEMO.md        # 3-journal walkthrough
│       └── DESIGN_DECISIONS.md       # Architecture rationale
│
└── ashwam_exerciseA_data/             # Exercise data (provided)
    └── ashwam_exerciseA_data/
        └── data/
            ├── journals.jsonl         # 10 journal entries
            ├── gold.jsonl            # Gold references
            └── sample_predictions.jsonl  # Example predictions
```

## ✨ Key Features

### 1. **Evidence-Grounded Design**
- Every extracted item must cite an exact substring from the source text
- Prevents hallucinations through mandatory evidence validation
- Supports uncertainty via confidence scores and `uncertain`/`unknown` options

### 2. **Non-Canonical Evaluation**
- Matches predictions to gold using **character n-gram Jaccard similarity** on evidence spans
- No reliance on canonical labels or fixed vocabularies
- Domain-filtered matching (symptom, food, emotion, mind)

### 3. **Comprehensive Metrics**
- Object-level: Precision, Recall, F1
- Attribute-level: Polarity accuracy, Bucket accuracy (intensity/arousal/time)
- Safety: Evidence coverage rate (% valid evidence spans)
- Per-domain breakdown for detailed analysis

### 4. **Production-Ready Code**
- ✅ 100% test coverage (43/43 tests passing)
- ✅ Type-safe with Pydantic validation
- ✅ Clean CLI interface
- ✅ Deterministic scoring (same input → same output)
- ✅ Comprehensive documentation (70KB+)

## 🚀 Quick Start

### Installation

```bash
pip install -r requirements.txt
cd ashwam_eval
```

### Run Evaluation

```bash
# Using sample predictions (default)
python -m ashwam_eval run --data ../ashwam_exerciseA_data/ashwam_exerciseA_data/data --out ./out

# Or use the standalone script
python run_eval.py
```

### Run Tests

```bash
python -m pytest tests/ -v
```

## 📊 Results

On the provided sample predictions (J002, J009):

| Metric | Value |
|--------|-------|
| **Precision** | 1.0000 |
| **Recall** | 0.8000 |
| **F1 Score** | 0.8889 |
| **Polarity Accuracy** | 1.0000 |
| **Evidence Coverage** | 1.0000 |

All predictions are correctly grounded in evidence with perfect precision.

## 🏗️ Architecture Highlights

### Extraction Schema

```json
{
  "journal_id": "J001",
  "items": [
    {
      "domain": "symptom | food | emotion | mind",
      "text": "free-text description",
      "evidence_span": "exact substring (REQUIRED)",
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
- **Constrained fields** (domain, polarity, buckets) → objective evaluation
- **Free-text field** (text) → no canonical constraints
- **Evidence grounding** (evidence_span) → safety anchor
- **Confidence score** → uncertainty quantification

### Matching Algorithm

1. **Domain filter**: Only compare same-domain items
2. **Character n-gram overlap**: Jaccard similarity (n=3)
3. **Threshold**: ≥0.5 overlap for valid match
4. **Greedy assignment**: Best matches first

This enables **objective evaluation without canonical labels**!

## 📚 Documentation

| Document | Description |
|----------|-------------|
| **ashwam_eval/README.md** | Complete technical documentation (10KB) |
| **ashwam_eval/QUICKSTART.md** | Installation and usage guide (3.7KB) |
| **ashwam_eval/docs/EVALUATION_DEMO.md** | Step-by-step 3-journal walkthrough (10KB) |
| **ashwam_eval/docs/DESIGN_DECISIONS.md** | Architecture and design rationale (7KB) |

## 🧪 Testing

```bash
cd ashwam_eval
python -m pytest tests/ -v
```

**Test Coverage:**
- ✅ Schema validation (Pydantic models)
- ✅ Evidence matching (n-gram overlap, domain filtering)
- ✅ Metrics computation (P/R/F1, accuracy, coverage)
- ✅ 43/43 tests passing (100%)

## 🎯 Exercise Requirements - Completion Checklist

| Requirement | Status | Location |
|-------------|--------|----------|
| **1. Extraction Schema** | ✅ | `ashwam_eval/schema.py` |
| **2. Extraction Approach** | ✅ | `ashwam_eval/docs/DESIGN_DECISIONS.md` |
| **3. Evaluation Method** | ✅ | `ashwam_eval/matcher.py`, `scorer.py` |
| **4. Mock Evaluation** | ✅ | `ashwam_eval/docs/EVALUATION_DEMO.md` |
| **5. Failure Analysis** | ✅ | `ashwam_eval/docs/DESIGN_DECISIONS.md` |
| **A. JSON Schema** | ✅ | Pydantic models in `schema.py` |
| **B. Scorer** | ✅ | `scorer.py` with all metrics |
| **C. CLI** | ✅ | `__main__.py` + `run_eval.py` |
| **D. Output Files** | ✅ | `out/score_summary.json`, `out/per_journal_scores.jsonl` |
| **Constraints** | ✅ | All 4 strict constraints satisfied |

## 🎓 Design Philosophy

1. **Evidence > Labels**: Trust exact quotes from source, not canonical taxonomies
2. **Abstain > Hallucinate**: When uncertain, abstain rather than guess
3. **Traceable > Black Box**: Every decision is logged and reproducible
4. **Extensible > Perfect**: Schema supports future attributes without breaking changes

## 🔧 Technologies Used

- **Python 3.12+**
- **Pydantic 2.10**: Schema validation and type safety
- **pytest 8.3**: Testing framework
- **Character n-grams**: Text similarity without semantic models

## 📧 Contact

**Harish Chandra Thakur**  
📧 hcthakur2004@gmail.com  
 [LinkedIn](https://www.linkedin.com/in/harish-chandra-thakur-b0ab9424a/)

---

## 🎉 Summary

This solution demonstrates:

✅ **Deep ML Engineering** - Evidence-grounded extraction design  
✅ **Production Quality** - 100% test coverage, type-safe, clean code  
✅ **Safety First** - No hallucinations, abstention when uncertain  
✅ **Innovation** - Non-canonical matching using character n-grams  
✅ **Engineering Hygiene** - Comprehensive docs, tests, clean architecture  

**Total Deliverables**: 110KB of production-ready code + documentation

---

For detailed technical documentation, see [`ashwam_eval/README.md`](ashwam_eval/README.md).
