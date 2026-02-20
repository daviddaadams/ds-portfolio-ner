"""
spacy_ner.py — spaCy NER inference wrapper
===========================================
Loads a trained spaCy pipeline and provides a clean interface for
entity extraction. Supports both rule-based and trained models.

Usage:
    from src.spacy_ner import SpacyNER

    ner = SpacyNER("models/spacy_ner")           # trained custom model
    ner = SpacyNER("en_core_web_sm")              # spaCy pretrained model
    results = ner.predict("Apple released iOS 18 in September 2024.")
    batch   = ner.predict_batch(["sentence 1", "sentence 2"])
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterator

import spacy
from spacy.language import Language
from spacy.tokens import Doc, Span


@dataclass
class Entity:
    """A single detected named entity."""
    text: str
    label: str
    start_char: int
    end_char: int
    start_token: int
    end_token: int
    score: float | None = None  # confidence if available

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class NERResult:
    """Full NER result for one text input."""
    text: str
    entities: list[Entity]
    model: str

    @property
    def entity_count(self) -> int:
        return len(self.entities)

    def by_label(self, label: str) -> list[Entity]:
        """Filter entities by label."""
        return [e for e in self.entities if e.label == label]

    def to_dict(self) -> dict:
        return {
            "text": self.text,
            "entities": [e.to_dict() for e in self.entities],
            "model": self.model,
            "entity_count": self.entity_count,
        }

    def __repr__(self) -> str:
        entity_strs = [f"{e.text!r}:{e.label}" for e in self.entities]
        return f"NERResult(entities=[{', '.join(entity_strs)}])"


class SpacyNER:
    """
    Thin wrapper around a spaCy NLP pipeline for named entity recognition.

    Handles model loading, batch inference, and result formatting.

    Args:
        model_path: Path to a saved spaCy model directory, OR the name of a
                    spaCy model package (e.g. "en_core_web_sm").
        disable:    Pipeline components to disable during inference (keeps
                    only NER active by default for speed).

    Example:
        >>> ner = SpacyNER("en_core_web_sm")
        >>> result = ner.predict("Tesla stock rose 5% in January 2024.")
        >>> for entity in result.entities:
        ...     print(entity.label, entity.text)
        ORG Tesla
        DATE January 2024
    """

    def __init__(
        self,
        model_path: str | Path = "en_core_web_sm",
        disable: list[str] | None = None,
    ) -> None:
        self.model_path = str(model_path)
        self._disable = disable or []
        self.nlp = self._load_model()

    def _load_model(self) -> Language:
        """Load spaCy model from disk or package name."""
        path = Path(self.model_path)
        if path.exists() and path.is_dir():
            nlp = spacy.load(path)
        else:
            try:
                nlp = spacy.load(self.model_path)
            except OSError as exc:
                raise OSError(
                    f"Could not load spaCy model '{self.model_path}'. "
                    f"Run: python -m spacy download {self.model_path}"
                ) from exc

        if self._disable:
            for comp in self._disable:
                if comp in nlp.pipe_names:
                    nlp.disable_pipe(comp)

        return nlp

    @property
    def labels(self) -> list[str]:
        """Entity labels known to this model."""
        if "ner" in self.nlp.pipe_names:
            return list(self.nlp.get_pipe("ner").labels)
        return []

    @property
    def model_name(self) -> str:
        return self.model_path

    def _span_to_entity(self, span: Span) -> Entity:
        return Entity(
            text=span.text,
            label=span.label_,
            start_char=span.start_char,
            end_char=span.end_char,
            start_token=span.start,
            end_token=span.end,
        )

    def predict(self, text: str) -> NERResult:
        """Run NER on a single string.

        Args:
            text: Raw text to analyse.

        Returns:
            NERResult with all detected entities.
        """
        doc: Doc = self.nlp(text)
        entities = [self._span_to_entity(ent) for ent in doc.ents]
        return NERResult(text=text, entities=entities, model=self.model_name)

    def predict_batch(
        self,
        texts: list[str],
        batch_size: int = 32,
    ) -> list[NERResult]:
        """Run NER on a list of texts using spaCy's efficient pipe().

        Args:
            texts:      List of raw text strings.
            batch_size: Batch size for spaCy's internal pipeline.

        Returns:
            List of NERResult objects in the same order as input.
        """
        results: list[NERResult] = []
        docs: Iterator[Doc] = self.nlp.pipe(texts, batch_size=batch_size)
        for text, doc in zip(texts, docs):
            entities = [self._span_to_entity(ent) for ent in doc.ents]
            results.append(NERResult(text=text, entities=entities, model=self.model_name))
        return results

    def predict_jsonl(
        self,
        input_path: str | Path,
        output_path: str | Path | None = None,
        text_key: str = "text",
        batch_size: int = 32,
    ) -> list[dict]:
        """Run NER over a JSONL file and optionally write results.

        Args:
            input_path:  Path to a .jsonl file with one JSON object per line.
            output_path: Optional path to write results as JSONL.
            text_key:    Key in each JSON object containing the text.
            batch_size:  Batch size for inference.

        Returns:
            List of result dicts.
        """
        lines = Path(input_path).read_text().splitlines()
        records = [json.loads(line) for line in lines if line.strip()]
        texts = [r[text_key] for r in records]

        ner_results = self.predict_batch(texts, batch_size=batch_size)
        output = []
        for record, result in zip(records, ner_results):
            merged = {**record, "ner": result.to_dict()}
            output.append(merged)

        if output_path:
            out = Path(output_path)
            out.parent.mkdir(parents=True, exist_ok=True)
            with out.open("w") as f:
                for item in output:
                    f.write(json.dumps(item) + "\n")

        return output

    def visualise(self, text: str, style: str = "ent") -> None:
        """Render entity annotations in a Jupyter notebook or terminal.

        Args:
            text:  Text to annotate.
            style: "ent" for entity highlight, "dep" for dependency parse.
        """
        doc = self.nlp(text)
        try:
            from spacy import displacy  # type: ignore
            displacy.render(doc, style=style, jupyter=True)
        except Exception:
            # Fallback plain-text display
            for ent in doc.ents:
                print(f"[{ent.label_:>10}] {ent.text!r}  ({ent.start_char}:{ent.end_char})")

    def __repr__(self) -> str:
        return (
            f"SpacyNER(model={self.model_path!r}, "
            f"labels={self.labels}, "
            f"pipes={self.nlp.pipe_names})"
        )


# ── CLI demo ─────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run spaCy NER on input text")
    parser.add_argument("--model",  default="en_core_web_sm", help="Model path or name")
    parser.add_argument("--text",   default=None, help="Text to analyse")
    parser.add_argument("--input",  default=None, help="JSONL file to process")
    parser.add_argument("--output", default=None, help="Output JSONL path")
    args = parser.parse_args()

    ner = SpacyNER(args.model)
    print(f"Loaded: {ner}")

    if args.input:
        results = ner.predict_jsonl(args.input, args.output)
        print(f"Processed {len(results)} records")
    elif args.text:
        result = ner.predict(args.text)
        print(f"\n{result.text}")
        for ent in result.entities:
            print(f"  [{ent.label:>10}]  '{ent.text}'  ({ent.start_char}:{ent.end_char})")
    else:
        demo_texts = [
            "Apple Inc. reported revenue of $117.2 billion in Q1 2024.",
            "Microsoft launched Windows 11 on October 5, 2021.",
            "Anthropic raised $2.75 billion from Google in October 2023.",
        ]
        print("\n--- Demo Predictions ---")
        for result in ner.predict_batch(demo_texts):
            print(f"\n{result.text}")
            for ent in result.entities:
                print(f"  [{ent.label:>10}]  '{ent.text}'")
