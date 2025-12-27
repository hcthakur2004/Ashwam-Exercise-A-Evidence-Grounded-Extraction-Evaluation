# Quick Start Guide

This is a production-quality evaluation pipeline for evidence-grounded extraction from Ashwam journal data.

## Installation

```bash
pip install -r requirements.txt
cd ashwam_eval

```

## Running the Evaluation

### Option 1: Using the Python Script (Recommended)

```bash
python run_eval.py
```

This will:
1. Load journals from `../ashwam_exerciseA_data/ashwam_exerciseA_data/data`
2. Load gold references 
3. Use the sample predictions provided
4. Run the evaluation
5. Write outputs to `./out/`

### Option 2: Using the CLI Module

```bash  
python -m ashwam_eval run --data ../ashwam_exerciseA_data/ashwam_exerciseA_data/data --out ./out --verbose
```

With custom predictions:

```bash
python -m ashwam_eval run --data ../ashwam_exerciseA_data/ashwam_exerciseA_data/data --predictions ./my_predictions.jsonl --out ./out --verbose
```

## Running Tests

```bash
python -m pytest
```

## Output Files

After running, you'll find:

- `out/score_summary.json` - Aggregate metrics across all journals
- `out/per_journal_scores.jsonl` - Per-journal breakdown with match details

## Expected Results (on sample data)

The sample predictions should achieve:
- **Precision**: ~1.00 (all predictions are valid)
- **Recall**: ~0.80-1.00 (most gold items are found)
- **F1**: ~0.90-1.00
- **Evidence Coverage**: 1.00 (all predictions grounded)

## Project Structure

```
ashwam_eval/
├── ashwam_eval/          # Main package
│   ├── __init__.py
│   ├── __main__.py       # CLI entrypoint
│   ├── schema.py         # Pydantic models  
│   ├── matcher.py        # Evidence-based matching
│   ├── scorer.py         # Evaluation metrics
│   └── utils.py          # I/O utilities
├── tests/                # Test suite
│   ├── test_schema.py
│   ├── test_matcher.py
│   └── test_scorer.py
├── docs/                 # Documentation
│   ├── EVALUATION_DEMO.md
│   └── DESIGN_DECISIONS.md
├── run_eval.py           # Simple runner script
├── requirements.txt
└── README.md            # Main documentation
```

## Key Design Principles

1. **Evidence Grounding**: Every extracted item must have an exact substring from source text
2. **Non-Canonical**: No fixed vocabulary - symptoms/food/emotions are free-text  
3. **Safe**: Abstains when uncertain rather than hallucinating
4. **Deterministic**: Same input always produces same output
5. **Extensible**: Easy to add new attributes or domains

## Next Steps

See the main [README.md](README.md) for:
- Detailed architecture documentation
- Extraction schema design
- Evaluation methodology
- Failure analysis

See [docs/EVALUATION_DEMO.md](docs/EVALUATION_DEMO.md) for:
- Step-by-step walkthrough on 3 example journals
- Matching process visualization
- TP/FP/FN derivation
- Metric computation examples

See [docs/DESIGN_DECISIONS.md](docs/DESIGN_DECISIONS.md) for:
- Rationale behind all design choices
- Trade-offs and alternatives considered
- Future extensions

## Troubleshooting

**Issue**: Module not found errors
**Solution**: Make sure you're in the `ashwam_eval` directory and dependencies are installed

**Issue**: File not found errors
**Solution**: Check that data path is correct relative to your current directory

**Issue**: Tests fail
**Solution**: Run `pytest tests/ -v` to see specific failures. Ensure dependencies are installed.

## Contact

This is a take-home exercise solution for Ashwam ML/AI position.  
For questions or issues, please refer to the comprehensive documentation in the README.md.
