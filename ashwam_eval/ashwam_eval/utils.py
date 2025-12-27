"""
Utility functions for loading data and writing results.
"""

import json
from pathlib import Path
from typing import Any, Dict, List, Union

from .schema import GoldReference, Journal, PredictionOutput


def load_jsonl(file_path: Union[Path, str]) -> List[Dict[str, Any]]:
    """
    Load JSONL file into list of dictionaries.

    Args:
        file_path: Path to JSONL file

    Returns:
        List of parsed JSON objects
    """
    file_path = Path(file_path)
    data = []

    with file_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:  # Skip empty lines
                data.append(json.loads(line))

    return data


def save_jsonl(data: List[Dict[str, Any]], file_path: Union[Path, str]) -> None:
    """
    Save list of dictionaries to JSONL file.

    Args:
        data: List of dictionaries to save
        file_path: Output file path
    """
    file_path = Path(file_path)
    file_path.parent.mkdir(parents=True, exist_ok=True)

    with file_path.open("w", encoding="utf-8") as f:
        for item in data:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")


def save_json(data: Dict[str, Any], file_path: Union[Path, str], indent: int = 2) -> None:
    """
    Save dictionary to JSON file.

    Args:
        data: Dictionary to save
        file_path: Output file path
        indent: JSON indentation level
    """
    file_path = Path(file_path)
    file_path.parent.mkdir(parents=True, exist_ok=True)

    with file_path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=indent)


def load_journals(data_dir: Union[Path, str]) -> Dict[str, Journal]:
    """
    Load journals from data directory.

    Args:
        data_dir: Path to data directory

    Returns:
        Dictionary mapping journal_id to Journal object
    """
    data_dir = Path(data_dir)
    journals_path = data_dir / "journals.jsonl"

    journals = {}
    for data in load_jsonl(journals_path):
        journal = Journal(**data)
        journals[journal.journal_id] = journal

    return journals


def load_gold_references(data_dir: Union[Path, str]) -> Dict[str, GoldReference]:
    """
    Load gold references from data directory.

    Args:
        data_dir: Path to data directory

    Returns:
        Dictionary mapping journal_id to GoldReference object
    """
    data_dir = Path(data_dir)
    gold_path = data_dir / "gold.jsonl"

    references = {}
    for data in load_jsonl(gold_path):
        ref = GoldReference(**data)
        references[ref.journal_id] = ref

    return references


def load_predictions(predictions_path: Union[Path, str]) -> Dict[str, PredictionOutput]:
    """
    Load predictions from file.

    Args:
        predictions_path: Path to predictions file

    Returns:
        Dictionary mapping journal_id to PredictionOutput object
    """
    predictions_path = Path(predictions_path)

    predictions = {}
    for data in load_jsonl(predictions_path):
        pred = PredictionOutput(**data)
        predictions[pred.journal_id] = pred

    return predictions


def format_match_result(match: Any) -> Dict[str, Any]:
    """
    Format MatchResult for JSON serialization.

    Args:
        match: MatchResult object

    Returns:
        Dictionary with formatted match data
    """
    result = {
        "match_type": match.match_type,
        "overlap_score": round(match.overlap_score, 4),
    }

    if match.pred_item:
        result["predicted"] = {
            "domain": match.pred_item.domain,
            "text": match.pred_item.text,
            "evidence_span": match.pred_item.evidence_span,
            "polarity": match.pred_item.polarity,
            "intensity_bucket": match.pred_item.intensity_bucket,
            "arousal_bucket": match.pred_item.arousal_bucket,
            "time_bucket": match.pred_item.time_bucket,
        }

    if match.gold_item:
        result["gold"] = {
            "domain": match.gold_item.domain,
            "evidence_span": match.gold_item.evidence_span,
            "polarity": match.gold_item.polarity,
            "intensity_bucket": match.gold_item.intensity_bucket,
            "arousal_bucket": match.gold_item.arousal_bucket,
            "time_bucket": match.gold_item.time_bucket,
        }

    # Add correctness flags for TP matches
    if match.match_type == "TP":
        result["correctness"] = {
            "polarity": match.polarity_correct,
            "intensity_bucket": match.intensity_bucket_correct,
            "arousal_bucket": match.arousal_bucket_correct,
            "time_bucket": match.time_bucket_correct,
        }

    return result
