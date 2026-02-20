"""
transformer_ner.py — HuggingFace Transformers NER wrapper
==========================================================
Wraps the HuggingFace token-classification pipeline for named entity
recognition. Supports any model on the Hub that produces NER labels.

Default model: dslim/bert-base-NER
  - Trained on CoNLL-2003 (PER, ORG, LOC, MISC)
  - ~110M parameters, fast on CPU

Usage:
    from src.transformer_ner import TransformerNER

    ner = TransformerNER()                               # BERT default
    ner = TransformerNER("Jean-Baptiste/roberta-large-ner-english")
    result = ner.predict("Elon Musk founded SpaceX in 2002.")
    batch  = ner.predict_batch(["text 1", "text 2"])
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

# Optional tqdm progress bar — graceful fallback if not installed
try:
    from tqdm import tqdm
    _TQDM_AVAILABLE = True
except ImportError:
    _TQDM_AVAILABLE = False


@dataclass
class TransformerEntity:
    """A single entity span from a transformer model."""
    text: str
    label: str           # entity type (e.g. "PER", "ORG")
    score: float         # confidence 0–1
    start_char: int
    end_char: int
    word: str            # the raw subword token (useful for debugging)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class TransformerNERResult:
    """Full NER result for one text input."""
    text: str
    entities: list[TransformerEntity]
    model: str

    @property
    def entity_count(self) -> int:
        return len(self.entities)

    def by_label(self, label: str) -> list[TransformerEntity]:
        return [e for e in self.entities if e.label == label]

    def to_dict(self) -> dict:
        return {
            "text": self.text,
            "entities": [e.to_dict() for e in self.entities],
            "model": self.model,
            "entity_count": self.entity_count,
        }

    def __repr__(self) -> str:
        entity_strs = [f"{e.text!r}:{e.label}({e.score:.2f})" for e in self.entities]
        return f"TransformerNERResult(entities=[{', '.join(entity_strs)}])"


class TransformerNER:
    """
    HuggingFace token-classification pipeline wrapper for NER.

    Handles model loading, subword-to-word aggregation, and result
    formatting. Automatically uses GPU/MPS if available.

    Args:
        model_name_or_path: HuggingFace Hub model ID or local directory path.
                            Defaults to 'dslim/bert-base-NER'.
        aggregation_strategy: How to merge subword tokens into entity spans.
                              "simple" | "first" | "average" | "max"
                              (default "simple" → most common for NER).
        device: Device override. -1 = CPU, 0 = GPU 0, "mps" = Apple Silicon.
                If None, auto-detects.
        batch_size: Default batch size for pipeline inference.

    Example:
        >>> ner = TransformerNER()
        >>> result = ner.predict("OpenAI released GPT-4 in March 2023.")
        >>> for ent in result.entities:
        ...     print(f"{ent.label}: {ent.text!r}  ({ent.score:.2%})")
        ORG: 'OpenAI'  (99.5%)
        MISC: 'GPT-4'  (97.2%)
        DATE: 'March 2023'  (95.1%)
    """

    DEFAULT_MODEL = "dslim/bert-base-NER"

    def __init__(
        self,
        model_name_or_path: str = DEFAULT_MODEL,
        aggregation_strategy: str = "simple",
        device: int | str | None = None,
        batch_size: int = 16,
    ) -> None:
        self.model_name = model_name_or_path
        self.aggregation_strategy = aggregation_strategy
        self.batch_size = batch_size
        self._device = device
        self._pipeline = None  # lazy-loaded

    def _load(self) -> None:
        """Lazy-load the HuggingFace pipeline on first use."""
        if self._pipeline is not None:
            return

        try:
            from transformers import pipeline
        except ImportError as exc:
            raise ImportError(
                "transformers is required. Install with: pip install transformers"
            ) from exc

        device = self._device
        if device is None:
            device = self._auto_device()

        self._pipeline = pipeline(
            task="token-classification",
            model=self.model_name,
            aggregation_strategy=self.aggregation_strategy,
            device=device,
        )

    @staticmethod
    def _auto_device() -> int | str:
        """Pick the best available device."""
        try:
            import torch
            if torch.cuda.is_available():
                return 0          # first CUDA GPU
            if torch.backends.mps.is_available():
                return "mps"      # Apple Silicon
        except ImportError:
            pass
        return -1                 # CPU fallback

    @property
    def labels(self) -> list[str]:
        """Entity labels produced by this model (derived from pipeline config)."""
        self._load()
        id2label: dict = getattr(self._pipeline.model.config, "id2label", {})
        # Strip B- / I- prefixes and deduplicate
        raw = {v.replace("B-", "").replace("I-", "") for v in id2label.values() if v != "O"}
        return sorted(raw)

    def _parse_entity(self, raw: dict[str, Any]) -> TransformerEntity:
        """Convert a raw pipeline output dict into a TransformerEntity."""
        label = raw.get("entity_group") or raw.get("entity", "")
        # Normalise B-ORG / I-ORG → ORG
        label = label.removeprefix("B-").removeprefix("I-")
        return TransformerEntity(
            text=raw["word"].strip(),
            label=label,
            score=float(raw["score"]),
            start_char=raw["start"],
            end_char=raw["end"],
            word=raw["word"],
        )

    def predict(self, text: str) -> TransformerNERResult:
        """Run NER on a single string.

        Args:
            text: Raw text to analyse.

        Returns:
            TransformerNERResult with all detected entities.
        """
        self._load()
        raw_entities: list[dict] = self._pipeline(text)  # type: ignore[index]
        entities = [self._parse_entity(e) for e in raw_entities]
        return TransformerNERResult(text=text, entities=entities, model=self.model_name)

    def predict_batch(
        self,
        texts: list[str],
        batch_size: int | None = None,
        show_progress: bool = False,
    ) -> list[TransformerNERResult]:
        """Run NER over a list of texts.

        Args:
            texts:         List of raw strings.
            batch_size:    Override the instance default batch size.
            show_progress: Show tqdm progress bar (requires tqdm).

        Returns:
            List of TransformerNERResult objects in input order.
        """
        self._load()
        bs = batch_size or self.batch_size

        all_raw: list[list[dict]] = []
        batches = [texts[i : i + bs] for i in range(0, len(texts), bs)]
        iterator = tqdm(batches, desc="NER") if (show_progress and _TQDM_AVAILABLE) else batches

        for batch in iterator:
            raw_batch = self._pipeline(batch)  # type: ignore[arg-type]
            all_raw.extend(raw_batch)

        results: list[TransformerNERResult] = []
        for text, raw_entities in zip(texts, all_raw):
            if not isinstance(raw_entities, list):
                raw_entities = [raw_entities]
            entities = [self._parse_entity(e) for e in raw_entities]
            results.append(
                TransformerNERResult(text=text, entities=entities, model=self.model_name)
            )
        return results

    def predict_jsonl(
        self,
        input_path: str | Path,
        output_path: str | Path | None = None,
        text_key: str = "text",
        batch_size: int | None = None,
    ) -> list[dict]:
        """Run NER over a JSONL file and optionally persist results.

        Args:
            input_path:  Path to a .jsonl file (one JSON object per line).
            output_path: If given, writes annotated records to this path.
            text_key:    Key in each record containing the raw text.
            batch_size:  Override default batch size.

        Returns:
            List of annotated dicts.
        """
        lines = Path(input_path).read_text().splitlines()
        records = [json.loads(l) for l in lines if l.strip()]
        texts = [r[text_key] for r in records]

        ner_results = self.predict_batch(texts, batch_size=batch_size)
        output = [{**r, "ner": res.to_dict()} for r, res in zip(records, ner_results)]

        if output_path:
            out = Path(output_path)
            out.parent.mkdir(parents=True, exist_ok=True)
            with out.open("w") as f:
                for item in output:
                    f.write(json.dumps(item) + "\n")

        return output

    def compare_with_spacy(
        self,
        text: str,
        spacy_model: str = "en_core_web_sm",
    ) -> dict[str, list[dict]]:
        """Run both this transformer model and a spaCy model on the same text.

        Useful for quick side-by-side comparisons in notebooks.

        Args:
            text:        Text to analyse.
            spacy_model: spaCy model name or path.

        Returns:
            Dict with "transformer" and "spacy" keys, each containing entity lists.
        """
        from src.spacy_ner import SpacyNER

        transformer_result = self.predict(text)
        spacy_ner = SpacyNER(spacy_model)
        spacy_result = spacy_ner.predict(text)

        return {
            "text": text,
            "transformer": [e.to_dict() for e in transformer_result.entities],
            "spacy": [e.to_dict() for e in spacy_result.entities],
        }

    def __repr__(self) -> str:
        loaded = self._pipeline is not None
        return (
            f"TransformerNER(model={self.model_name!r}, "
            f"strategy={self.aggregation_strategy!r}, "
            f"loaded={loaded})"
        )


# ── CLI demo ─────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run transformer NER on input text")
    parser.add_argument(
        "--model", default=TransformerNER.DEFAULT_MODEL,
        help="HuggingFace model ID or local path"
    )
    parser.add_argument("--text",   default=None, help="Text to analyse")
    parser.add_argument("--input",  default=None, help="JSONL file to process")
    parser.add_argument("--output", default=None, help="Output JSONL path")
    args = parser.parse_args()

    ner = TransformerNER(args.model)

    if args.input:
        results = ner.predict_jsonl(args.input, args.output)
        print(f"Processed {len(results)} records")
    elif args.text:
        result = ner.predict(args.text)
        print(f"\n{result.text}")
        for ent in result.entities:
            print(f"  [{ent.label:>10}]  {ent.text!r}  ({ent.score:.2%})")
    else:
        demo_texts = [
            "Apple Inc. reported revenue of $117.2 billion in Q1 2024.",
            "Elon Musk founded SpaceX in Hawthorne, California in 2002.",
            "Anthropic raised $2.75 billion from Google in October 2023.",
        ]
        print(f"\nModel: {ner.model_name}")
        print("--- Demo Predictions ---")
        for result in ner.predict_batch(demo_texts, show_progress=True):
            print(f"\n{result.text}")
            for ent in result.entities:
                print(f"  [{ent.label:>6}]  {ent.text!r}  ({ent.score:.2%})")
