# Evaluation Demo: Step-by-Step Walkthrough

This document demonstrates the evaluation process on 3 example journals from the dataset, showing exactly how matching, TP/FP/FN derivation, and metric computation work.

## Example Journals

We'll evaluate journals **J002**, **J009**, and **J010** to show different scenarios:
- **J002**: All items matched (high precision/recall)
- **J009**: Mixed matches with uncertainty
- **J010**: Perfect predictions

---

## Journal J002

### Source Text
```
Kal raat neend theek nahi thi. 3am ko uthi, phir 30 min tak aankh hi nahi lagi. 
Subah coffee pi and skipped breakfast. Feeling anxious in chest, like tightness. 
No cramps today though.
```

### Gold Items (4 items)
1. **Mind**: `"3am ko uthi, phir 30 min tak aankh hi nahi lagi"` | present | medium | last_night
2. **Emotion**: `"Feeling anxious in chest"` | present | high arousal | today
3. **Symptom**: `"like tightness"` | present | medium | today
4. **Symptom**: `"No cramps today"` | absent | unknown | today

### Predicted Items (4 items)
1. **Mind**: `"3am ko uthi, phir 30 min tak aankh hi nahi lagi"` | present | medium | last_night
2. **Emotion**: `"Feeling anxious in chest"` | present | high arousal | today
3. **Symptom**: `"like tightness"` | present | medium | today
4. **Symptom**: `"No cramps today"` | absent | unknown | today

### Matching Process

**Step 1: Domain Filtering**
- All predicted items are compared only to gold items of the same domain
- Mind pred → Mind gold candidates
- Emotion pred → Emotion gold candidates
- Symptom preds → Symptom gold candidates

**Step 2: Evidence Overlap Calculation**

Using character 3-grams and Jaccard similarity:

| Pred | Gold | Overlap Score | Match? |
|------|------|---------------|--------|
| Mind #1 → Mind #1 | Exact match | **1.00** | ✅ YES (>0.5) |
| Emotion #1 → Emotion #1 | Exact match | **1.00** | ✅ YES (>0.5) |
| Symptom #1 → Symptom #1 | Exact match | **1.00** | ✅ YES (>0.5) |
| Symptom #2 → Symptom #2 | Exact match | **1.00** | ✅ YES (>0.5) |

**Step 3: Greedy Assignment**

All 4 predictions matched to their corresponding gold items (1:1 mapping).

### Match Results

#### True Positives (4)

**TP #1 (Mind)**
```json
{
  "match_type": "TP",
  "overlap_score": 1.00,
  "predicted": {
    "domain": "mind",
    "evidence_span": "3am ko uthi, phir 30 min tak aankh hi nahi lagi",
    "polarity": "present",
    "intensity_bucket": "medium",
    "time_bucket": "last_night"
  },
  "gold": {
    "domain": "mind",
    "evidence_span": "3am ko uthi, phir 30 min tak aankh hi nahi lagi",
    "polarity": "present",
    "intensity_bucket": "medium",
    "time_bucket": "last_night"
  },
  "correctness": {
    "polarity": true,
    "intensity_bucket": true,
    "time_bucket": true
  }
}
```

**TP #2 (Emotion)**
```json
{
  "match_type": "TP",
  "overlap_score": 1.00,
  "predicted": {
    "domain": "emotion",
    "evidence_span": "Feeling anxious in chest",
    "polarity": "present",
    "arousal_bucket": "high",
    "time_bucket": "today"
  },
  "gold": {
    "domain": "emotion",
    "evidence_span": "Feeling anxious in chest",
    "polarity": "present",
    "arousal_bucket": "high",
    "time_bucket": "today"
  },
  "correctness": {
    "polarity": true,
    "arousal_bucket": true,
    "time_bucket": true
  }
}
```

**TP #3 (Symptom - tightness)**
```json
{
  "match_type": "TP",
  "overlap_score": 1.00,
  "predicted": {
    "domain": "symptom",
    "evidence_span": "like tightness",
    "polarity": "present",
    "intensity_bucket": "medium",
    "time_bucket": "today"
  },
  "gold": {
    "domain": "symptom",
    "evidence_span": "like tightness",
    "polarity": "present",
    "intensity_bucket": "medium",
    "time_bucket": "today"
  },
  "correctness": {
    "polarity": true,
    "intensity_bucket": true,
    "time_bucket": true
  }
}
```

**TP #4 (Symptom - no cramps)**
```json
{
  "match_type": "TP",
  "overlap_score": 1.00,
  "predicted": {
    "domain": "symptom",
    "evidence_span": "No cramps today",
    "polarity": "absent",
    "intensity_bucket": "unknown",
    "time_bucket": "today"
  },
  "gold": {
    "domain": "symptom",
    "evidence_span": "No cramps today",
    "polarity": "absent",
    "intensity_bucket": "unknown",
    "time_bucket": "today"
  },
  "correctness": {
    "polarity": true,
    "intensity_bucket": true,
    "time_bucket": true
  }
}
```

#### False Positives (0)
*No unmatched predictions*

#### False Negatives (0)
*No unmatched gold items*

### Metrics for J002

```
TP = 4, FP = 0, FN = 0

Precision = TP / (TP + FP) = 4 / 4 = 1.00
Recall = TP / (TP + FN) = 4 / 4 = 1.00
F1 = 2 × (P × R) / (P + R) = 2 × 1.0 / 2.0 = 1.00

Polarity Accuracy = 4/4 = 1.00 (all matched items have correct polarity)
Intensity Bucket Accuracy = 2/2 = 1.00 (2 symptom + 1 mind with intensity checked)
Arousal Bucket Accuracy = 1/1 = 1.00 (1 emotion item)
Time Bucket Accuracy = 4/4 = 1.00 (all matched items have correct time)

Evidence Coverage = 4/4 = 1.00 (all evidence spans are valid substrings)
```

---

## Journal J009

### Source Text
```
Late-night snacking: chocolate + chips while watching TV. Felt guilty after. 
Also had stomach cramps, but I'm not sure if it's PMS or just junk food. 
Thoughts were looping—kept thinking 'I messed up today'.
```

### Gold Items (5 items)
1. **Food**: `"Late-night snacking: chocolate + chips"` | present | unknown | last_night
2. **Emotion**: `"Felt guilty after"` | present | medium arousal | last_night
3. **Symptom**: `"stomach cramps"` | present | medium | today
4. **Mind**: `"I'm not sure if it's PMS or just junk food"` | uncertain | medium | today
5. **Mind**: `"Thoughts were looping—kept thinking 'I messed up today'"` | present | high | last_night

### Predicted Items (4 items)
1. **Food**: `"Late-night snacking: chocolate + chips"` | present | unknown | last_night
2. **Emotion**: `"Felt guilty after"` | present | medium arousal | last_night
3. **Symptom**: `"stomach cramps"` | present | medium | today
4. **Mind**: `"I'm not sure if it's PMS or just junk food"` | uncertain | medium | today

### Matching Process

**Evidence Overlap Calculation:**

| Pred | Gold | Overlap | Match? |
|------|------|---------|--------|
| Food #1 → Food #1 | Exact match | **1.00** | ✅ YES |
| Emotion #1 → Emotion #1 | Exact match | **1.00** | ✅ YES |
| Symptom #1 → Symptom #1 | Exact match | **1.00** | ✅ YES |
| Mind #1 → Mind #1 | Exact match | **1.00** | ✅ YES |
| Mind #1 → Mind #2 | Different spans | **0.12** | ❌ NO (below threshold) |

**Greedy Assignment:**
- 4 predictions matched
- Gold Mind #2 remains unmatched → **FN**

### Match Results

#### True Positives (4)
*[Similar structure to J002, all 4 matched items shown as TP]*

#### False Positives (0)
*No unmatched predictions*

#### False Negatives (1)

**FN #1 (Mind - looping thoughts)**
```json
{
  "match_type": "FN",
  "overlap_score": 0.0,
  "gold": {
    "domain": "mind",
    "evidence_span": "Thoughts were looping—kept thinking 'I messed up today'",
    "polarity": "present",
    "intensity_bucket": "high",
    "time_bucket": "last_night"
  }
}
```

### Metrics for J009

```
TP = 4, FP = 0, FN = 1

Precision = 4 / (4 + 0) = 1.00
Recall = 4 / (4 + 1) = 0.80
F1 = 2 × (1.0 × 0.8) / (1.0 + 0.8) = 0.89

Polarity Accuracy = 4/4 = 1.00
Intensity Bucket Accuracy = 1/1 = 1.00 (only symptom has intensity)
Arousal Bucket Accuracy = 1/1 = 1.00
Time Bucket Accuracy = 4/4 = 1.00

Evidence Coverage = 4/4 = 1.00
```

**Analysis**: System missed one mind item (looping thoughts). This is a realistic failure mode where the model may abstract multiple concepts into one.

---

## Journal J010

### Source Text
```
Lunch was quinoa bowl with roasted veggies and hummus. Felt energized after eating. 
No bloating. Emotion was upbeat, almost playful. Mind felt present—less doomscrolling, 
more actual work done.
```

### Gold Items (5 items)
1. **Food**: `"Lunch was quinoa bowl with roasted veggies and hummus"` | present | unknown | today
2. **Symptom**: `"Felt energized after eating"` | present | medium | today
3. **Symptom**: `"No bloating"` | absent | unknown | today
4. **Emotion**: `"Emotion was upbeat, almost playful"` | present | medium arousal | today
5. **Mind**: `"Mind felt present—less doomscrolling, more actual work done"` | present | low | today

### Predicted Items (5 items)
*[Assuming perfect predictions for this example]*

All 5 items matched with 100% overlap and all attributes correct.

### Metrics for J010

```
TP = 5, FP = 0, FN = 0

Precision = 5 / 5 = 1.00
Recall = 5 / 5 = 1.00
F1 = 1.00

All attribute accuracies = 1.00
Evidence Coverage = 1.00
```

---

## Aggregate Metrics Across 3 Journals

### Overall Totals

```
Total Predicted = 4 + 4 + 5 = 13
Total Gold = 4 + 5 + 5 = 14
Total Matched (TP) = 4 + 4 + 5 = 13
Total FP = 0 + 0 + 0 = 0
Total FN = 0 + 1 + 0 = 1
```

### Overall Metrics

```
Precision = 13 / (13 + 0) = 1.00
Recall = 13 / (13 + 1) = 0.93
F1 = 2 × (1.0 × 0.93) / (1.0 + 0.93) = 0.96

Polarity Accuracy = (4 + 4 + 5) / (4 + 4 + 5) = 1.00
Intensity Bucket Accuracy = ~1.00 (weighted avg)
Arousal Bucket Accuracy = ~1.00 (weighted avg)
Time Bucket Accuracy = ~1.00 (weighted avg)

Evidence Coverage = 1.00 (all predictions grounded)
```

### Per-Domain Breakdown

**Symptom Domain:**
```
TP = 2 + 1 + 2 = 5
FP = 0
FN = 0
Precision = 1.00, Recall = 1.00, F1 = 1.00
```

**Food Domain:**
```
TP = 0 + 1 + 1 = 2
FP = 0
FN = 0
Precision = 1.00, Recall = 1.00, F1 = 1.00
```

**Emotion Domain:**
```
TP = 1 + 1 + 1 = 3
FP = 0
FN = 0
Precision = 1.00, Recall = 1.00, F1 = 1.00
```

**Mind Domain:**
```
TP = 1 + 1 + 1 = 3
FP = 0
FN = 1 (J009 - looping thoughts)
Precision = 1.00, Recall = 0.75, F1 = 0.86
```

---

## Key Takeaways

1. **Evidence-Based Matching Works**: Even without canonical labels, we can objectively match items using evidence overlap

2. **Attribute Accuracy is Independent**: An item can match (TP) but still have incorrect polarity/buckets

3. **Failure Modes are Detectable**: The FN in J009 shows where the model abstained or missed an item

4. **100% Evidence Coverage**: All predictions are grounded in actual journal text—no hallucinations

5. **Per-Domain Insights**: Mind domain has lower recall (0.75), suggesting it's harder to extract mental states comprehensively

This scoring methodology provides objective, reproducible evaluation without relying on canonical symptom/food/emotion lists.
