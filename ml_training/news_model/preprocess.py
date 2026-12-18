"""Dataset loading, cleaning, deduplication, and leakage-free splitting for fake news detection."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd
from sklearn.model_selection import train_test_split

LABEL_NAMES = ["REAL", "FAKE"]
LABEL2ID = {"REAL": 0, "FAKE": 1}
ID2LABEL = {0: "REAL", 1: "FAKE"}

DEFAULT_DATA_DIR = Path(__file__).resolve().parents[1] / "datasets" / "news"
DEFAULT_RESULTS_DIR = Path(__file__).resolve().parents[1] / "results" / "news"

LIAR_COLUMNS = [
    "id",
    "label",
    "statement",
    "subject",
    "speaker",
    "speaker_job",
    "state",
    "party",
    "barely_true_counts",
    "false_counts",
    "half_true_counts",
    "mostly_true_counts",
    "pants_on_fire_counts",
    "context",
]

_BINARY_LABEL_ALIASES = {
    "real": "REAL",
    "true": "REAL",
    "reliable": "REAL",
    "mostly-true": "REAL",
    "0": "REAL",
    "fake": "FAKE",
    "false": "FAKE",
    "unreliable": "FAKE",
    "barely-true": "FAKE",
    "pants-fire": "FAKE",
    "pants_on_fire": "FAKE",
    "1": "FAKE",
}

_REUTERS_DATELINE_RE = re.compile(r"^[A-Z][A-Z\s.,/()-]{1,40}\(\s*Reuters\s*\)\s*[-–—]?\s*", flags=re.IGNORECASE)
_URL_RE = re.compile(r"https?://\S+|www\.\S+", flags=re.IGNORECASE)
_WHITESPACE_RE = re.compile(r"\s+")


def clean_news_text(text: str, strip_datelines: bool = True) -> str:
    """Clean news text while preserving meaningful linguistic signal."""
    if not isinstance(text, str):
        text = "" if text is None or pd.isna(text) else str(text)
    cleaned = text.strip()
    if strip_datelines:
        cleaned = _REUTERS_DATELINE_RE.sub("", cleaned)
    cleaned = _URL_RE.sub(" ", cleaned)
    cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip()
    return cleaned


def _normalize_label(raw_label: object, liar_half_true: str = "exclude") -> Optional[str]:
    val = str(raw_label).strip().lower()
    if val == "half-true":
        if liar_half_true == "real":
            return "REAL"
        if liar_half_true == "fake":
            return "FAKE"
        return None
    return _BINARY_LABEL_ALIASES.get(val)


def _load_isot_pair(fake_csv: Path, true_csv: Path, strip_datelines: bool) -> pd.DataFrame:
    df_fake = pd.read_csv(fake_csv)
    df_true = pd.read_csv(true_csv)
    df_fake["label_name"] = "FAKE"
    df_true["label_name"] = "REAL"
    combined = pd.concat([df_fake, df_true], ignore_index=True)

    titles = (
        combined["title"].fillna("").astype(str).apply(lambda t: clean_news_text(t, strip_datelines=False))
        if "title" in combined.columns
        else pd.Series([""] * len(combined), index=combined.index)
    )
    bodies = (
        combined["text"].fillna("").astype(str).apply(lambda t: clean_news_text(t, strip_datelines=strip_datelines))
        if "text" in combined.columns
        else pd.Series([""] * len(combined), index=combined.index)
    )
    combined["text"] = (titles + " " + bodies).str.strip()
    combined["label"] = combined["label_name"].map(LABEL2ID)
    combined["source_dataset"] = "isot"
    combined["declared_split"] = ""
    return combined[["text", "label", "label_name", "source_dataset", "declared_split"]]


def _load_liar_tsv(tsv_path: Path, split_name: str, liar_half_true: str, strip_datelines: bool) -> pd.DataFrame:
    df = pd.read_csv(tsv_path, sep="\t", header=None)
    if df.shape[1] >= len(LIAR_COLUMNS):
        df = df.iloc[:, : len(LIAR_COLUMNS)].copy()
        df.columns = LIAR_COLUMNS
    elif df.shape[1] >= 3:
        df = df.iloc[:, :3].copy()
        df.columns = ["id", "label", "statement"]
    else:
        raise ValueError(f"Unexpected column count ({df.shape[1]}) in LIAR TSV: {tsv_path}")

    df["label_name"] = df["label"].apply(lambda x: _normalize_label(x, liar_half_true=liar_half_true))
    df = df[df["label_name"].notna()].copy()
    df["text"] = df["statement"].fillna("").astype(str).apply(lambda t: clean_news_text(t, strip_datelines=strip_datelines))
    df["label"] = df["label_name"].map(LABEL2ID)
    df["source_dataset"] = "liar"
    df["declared_split"] = split_name
    return df[["text", "label", "label_name", "source_dataset", "declared_split"]]


def _load_generic_table(
    file_path: Path,
    text_col: Optional[str],
    title_col: Optional[str],
    label_col: Optional[str],
    liar_half_true: str,
    strip_datelines: bool,
) -> pd.DataFrame:
    sep = "\t" if file_path.suffix.lower() == ".tsv" else ","
    df = pd.read_csv(file_path, sep=sep)
    lower_map = {c.lower(): c for c in df.columns}

    resolved_label = label_col or lower_map.get("label") or lower_map.get("target") or lower_map.get("class")
    resolved_text = text_col or lower_map.get("text") or lower_map.get("statement") or lower_map.get("content") or lower_map.get("article")
    resolved_title = title_col or lower_map.get("title") or lower_map.get("headline")

    if resolved_label is None or (resolved_text is None and resolved_title is None):
        raise ValueError(
            f"Could not infer text/label columns in {file_path}. Available columns: {list(df.columns)}"
        )

    parts = []
    if resolved_title and resolved_title in df.columns:
        parts.append(df[resolved_title].fillna("").astype(str).apply(lambda t: clean_news_text(t, strip_datelines=False)))
    if resolved_text and resolved_text in df.columns:
        parts.append(df[resolved_text].fillna("").astype(str).apply(lambda t: clean_news_text(t, strip_datelines=strip_datelines)))
    combined_text = parts[0] if len(parts) == 1 else (parts[0] + " " + parts[1]).str.strip()

    out = pd.DataFrame()
    out["text"] = combined_text
    out["label_name"] = df[resolved_label].apply(lambda x: _normalize_label(x, liar_half_true=liar_half_true))
    out = out[out["label_name"].notna()].copy()
    out["label"] = out["label_name"].map(LABEL2ID)
    out["source_dataset"] = file_path.stem
    split_col = lower_map.get("split")
    out["declared_split"] = df.loc[out.index, split_col].astype(str).str.lower() if split_col else ""
    return out[["text", "label", "label_name", "source_dataset", "declared_split"]]


def load_news_dataset(
    data_dir: Path = DEFAULT_DATA_DIR,
    input_file: Optional[Path] = None,
    text_col: Optional[str] = None,
    title_col: Optional[str] = None,
    label_col: Optional[str] = None,
    liar_half_true: str = "exclude",
    strip_datelines: bool = True,
    deduplicate: bool = True,
) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """Load ISOT (Fake.csv + True.csv), LIAR (.tsv), or a custom CSV/TSV dataset."""
    frames: List[pd.DataFrame] = []
    data_dir = Path(data_dir)

    if input_file is not None:
        frames.append(
            _load_generic_table(
                Path(input_file),
                text_col=text_col,
                title_col=title_col,
                label_col=label_col,
                liar_half_true=liar_half_true,
                strip_datelines=strip_datelines,
            )
        )
    else:
        if not data_dir.exists():
            raise FileNotFoundError(
                f"News dataset directory not found: {data_dir}. "
                "Place Fake.csv & True.csv, LIAR .tsv files, or a labeled CSV inside it."
            )

        fake_csv = next((p for p in data_dir.rglob("Fake.csv")), None)
        true_csv = next((p for p in data_dir.rglob("True.csv")), None)
        if fake_csv and true_csv:
            frames.append(_load_isot_pair(fake_csv, true_csv, strip_datelines=strip_datelines))

        for tsv_name, split_name in [("train.tsv", "train"), ("valid.tsv", "val"), ("test.tsv", "test")]:
            found_tsv = next((p for p in data_dir.rglob(tsv_name)), None)
            if found_tsv:
                frames.append(_load_liar_tsv(found_tsv, split_name, liar_half_true, strip_datelines))

        if not frames:
            csv_candidates = sorted(
                [p for p in data_dir.rglob("*") if p.is_file() and p.suffix.lower() in {".csv", ".tsv"}]
            )
            for candidate in csv_candidates:
                try:
                    frames.append(
                        _load_generic_table(
                            candidate,
                            text_col=text_col,
                            title_col=title_col,
                            label_col=label_col,
                            liar_half_true=liar_half_true,
                            strip_datelines=strip_datelines,
                        )
                    )
                except ValueError:
                    continue

    if not frames:
        raise ValueError(
            f"No supported fake-news dataset files found in {data_dir}. "
            "Expected Fake.csv + True.csv, LIAR train.tsv/valid.tsv/test.tsv, or a CSV with text & label columns."
        )

    df = pd.concat(frames, ignore_index=True)
    initial_rows = len(df)

    df = df[df["text"].str.len() > 0].copy()
    non_empty_rows = len(df)

    if deduplicate:
        df["text_hash"] = df["text"].apply(lambda t: hashlib.sha256(t.lower().encode("utf-8")).hexdigest())
        df = df.drop_duplicates(subset=["text_hash"]).drop(columns=["text_hash"])

    df = df.reset_index(drop=True)
    if df["label"].nunique() < 2:
        raise ValueError("Dataset must contain both REAL (0) and FAKE (1) samples.")

    stats = {
        "initial_rows": int(initial_rows),
        "dropped_empty": int(initial_rows - non_empty_rows),
        "dropped_duplicates": int(non_empty_rows - len(df)),
        "final_rows": int(len(df)),
    }
    return df, stats


def split_news_dataset(
    df: pd.DataFrame,
    val_size: float = 0.15,
    test_size: float = 0.15,
    seed: int = 42,
    respect_existing_splits: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Create leakage-free stratified train/val/test splits BEFORE any vectorization."""
    has_all_declared = (
        respect_existing_splits
        and (df["declared_split"] == "train").any()
        and (df["declared_split"] == "val").any()
        and (df["declared_split"] == "test").any()
        and not (df["declared_split"] == "").any()
    )
    if has_all_declared:
        return (
            df[df["declared_split"] == "train"].reset_index(drop=True),
            df[df["declared_split"] == "val"].reset_index(drop=True),
            df[df["declared_split"] == "test"].reset_index(drop=True),
        )

    train_val_df, test_df = train_test_split(df, test_size=test_size, stratify=df["label"], random_state=seed)
    rel_val = val_size / (1.0 - test_size)
    train_df, val_df = train_test_split(train_val_df, test_size=rel_val, stratify=train_val_df["label"], random_state=seed)
    return train_df.reset_index(drop=True), val_df.reset_index(drop=True), test_df.reset_index(drop=True)


def save_news_manifests(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    output_dir: Path,
    stats: Optional[Dict[str, int]] = None,
) -> Path:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = pd.concat(
        [train_df.assign(split="train"), val_df.assign(split="val"), test_df.assign(split="test")],
        ignore_index=True,
    )
    manifest_path = output_dir / "splits_manifest.csv"
    manifest.to_csv(manifest_path, index=False)

    summary = {
        "counts": {
            "train": int(len(train_df)),
            "val": int(len(val_df)),
            "test": int(len(test_df)),
            "total": int(len(manifest)),
        },
        "class_distribution": {
            name: split_df["label_name"].value_counts().to_dict()
            for name, split_df in [("train", train_df), ("val", val_df), ("test", test_df)]
        },
        "stats": stats or {},
    }
    (output_dir / "dataset_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return manifest_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Load, clean, deduplicate, and split fake news dataset.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--input-file", type=Path, default=None)
    parser.add_argument("--text-col", type=str, default=None)
    parser.add_argument("--title-col", type=str, default=None)
    parser.add_argument("--label-col", type=str, default=None)
    parser.add_argument("--liar-half-true", choices=["exclude", "fake", "real"], default="exclude")
    parser.add_argument("--keep-datelines", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--val-size", type=float, default=0.15)
    parser.add_argument("--test-size", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    df, stats = load_news_dataset(
        data_dir=args.data_dir,
        input_file=args.input_file,
        text_col=args.text_col,
        title_col=args.title_col,
        label_col=args.label_col,
        liar_half_true=args.liar_half_true,
        strip_datelines=not args.keep_datelines,
    )
    train_df, val_df, test_df = split_news_dataset(df, val_size=args.val_size, test_size=args.test_size, seed=args.seed)
    manifest_path = save_news_manifests(train_df, val_df, test_df, args.output_dir, stats=stats)
    print(f"Saved news manifest to: {manifest_path}")
    print(f"Train: {len(train_df)}, Validation: {len(val_df)}, Test: {len(test_df)}")
    print("Stats:", stats)


if __name__ == "__main__":
    main()
