"""
train_ner.py — Custom NER training with spaCy v3
=================================================
Trains a Named Entity Recognition model on business-domain entities:
  COMPANY | PRODUCT | MONEY | DATE

Usage:
    python src/train_ner.py                         # train with defaults
    python src/train_ner.py --n-iter 30 --dropout 0.4
    python src/train_ner.py --data data/sample_train.json --out models/spacy_ner
"""

from __future__ import annotations

import json
import random
import warnings
from pathlib import Path
from typing import Any

import typer
from rich.console import Console
from rich.progress import track
from rich.table import Table

warnings.filterwarnings("ignore")

import spacy
from spacy.tokens import DocBin
from spacy.training import Example
from spacy.util import compounding, minibatch

console = Console()

# ── Label set ─────────────────────────────────────────────────────────────────
LABELS = ["COMPANY", "PRODUCT", "MONEY", "DATE"]


# ── Data loading ──────────────────────────────────────────────────────────────

def load_training_data(path: str | Path) -> list[tuple[str, dict]]:
    """Load annotated data from JSON and convert to spaCy training format.

    Returns list of (text, {"entities": [(start, end, label), ...]}) tuples.
    """
    path = Path(path)
    with path.open() as f:
        raw = json.load(f)

    training_data: list[tuple[str, dict]] = []
    skipped = 0

    for item in raw:
        text = item["text"]
        entities = [
            (e["start"], e["end"], e["label"])
            for e in item.get("entities", [])
        ]
        # Basic sanity check: spans must not overlap
        try:
            doc = spacy.blank("en").make_doc(text)
            _validate_entities(doc, entities)
            training_data.append((text, {"entities": entities}))
        except ValueError as exc:
            console.print(f"[yellow]Skipping invalid example:[/yellow] {exc}")
            skipped += 1

    console.print(
        f"[green]Loaded {len(training_data)} examples[/green] "
        f"({skipped} skipped due to alignment errors)"
    )
    return training_data


def _validate_entities(doc, entities: list[tuple[int, int, str]]) -> None:
    """Raise ValueError if any entity span is misaligned with tokenisation."""
    for start, end, label in entities:
        span = doc.char_span(start, end, label=label)
        if span is None:
            raise ValueError(
                f"Entity [{start}:{end}] '{doc.text[start:end]}' "
                f"cannot be aligned to token boundaries"
            )


def split_data(
    data: list[tuple[str, dict]],
    train_ratio: float = 0.8,
    seed: int = 42,
) -> tuple[list, list]:
    """80/20 train/dev split."""
    random.seed(seed)
    shuffled = data.copy()
    random.shuffle(shuffled)
    split = int(len(shuffled) * train_ratio)
    return shuffled[:split], shuffled[split:]


# ── Model construction ────────────────────────────────────────────────────────

def build_model(
    base_model: str | None = None,
    labels: list[str] = LABELS,
) -> spacy.language.Language:
    """Create or extend a spaCy pipeline with an NER component.

    Args:
        base_model: Name of a pretrained spaCy model (e.g. "en_core_web_sm").
                    If None, creates a blank English pipeline.
        labels:     Entity label strings to register on the NER head.
    """
    if base_model:
        nlp = spacy.load(base_model, disable=["ner"])
        console.print(f"[blue]Loaded base model:[/blue] {base_model}")
    else:
        nlp = spacy.blank("en")
        console.print("[blue]Created blank English model[/blue]")

    # Add NER to the pipeline (or retrieve it if it already exists)
    if "ner" not in nlp.pipe_names:
        ner = nlp.add_pipe("ner", last=True)
    else:
        ner = nlp.get_pipe("ner")

    for label in labels:
        ner.add_label(label)

    console.print(f"[blue]Registered labels:[/blue] {labels}")
    return nlp


# ── Training loop ─────────────────────────────────────────────────────────────

def train(
    nlp: spacy.language.Language,
    train_data: list[tuple[str, dict]],
    dev_data: list[tuple[str, dict]],
    n_iter: int = 20,
    dropout: float = 0.35,
    batch_start: float = 4.0,
    batch_stop: float = 32.0,
    batch_compound: float = 1.001,
) -> dict[str, list[float]]:
    """Train the NER pipeline and return loss history.

    Key parameters:
        dropout:         Regularisation via dropout (prevents memorisation)
        batch_start/stop: compounding mini-batch sizes (warm-up for optimiser)
        batch_compound:  Growth factor for mini-batch size each step
    """
    history: dict[str, list[float]] = {"train_loss": [], "dev_f1": []}

    # Only update NER weights — freeze other pipes (tok2vec, parser, etc.)
    other_pipes = [pipe for pipe in nlp.pipe_names if pipe != "ner"]
    with nlp.select_pipes(enable="ner"):
        optimizer = nlp.begin_training()

        console.print(f"\n[bold cyan]Training for {n_iter} iterations...[/bold cyan]\n")

        for itn in range(n_iter):
            random.shuffle(train_data)
            losses: dict[str, float] = {}

            # compounding() yields batches that grow from batch_start → batch_stop
            batches = minibatch(
                train_data,
                size=compounding(batch_start, batch_stop, batch_compound),
            )

            for batch in batches:
                examples = []
                for text, annotations in batch:
                    doc = nlp.make_doc(text)
                    example = Example.from_dict(doc, annotations)
                    examples.append(example)

                nlp.update(
                    examples,
                    drop=dropout,
                    losses=losses,
                    sgd=optimizer,
                )

            train_loss = losses.get("ner", 0.0)
            history["train_loss"].append(train_loss)

            # Evaluate on dev set every 5 iterations
            if (itn + 1) % 5 == 0 or itn == n_iter - 1:
                dev_scores = evaluate_model(nlp, dev_data)
                f1 = dev_scores.get("f1", 0.0)
                history["dev_f1"].append(f1)
                console.print(
                    f"  Iter {itn + 1:>3}/{n_iter} | "
                    f"loss={train_loss:.4f} | "
                    f"dev_F1={f1:.4f}"
                )
            else:
                console.print(
                    f"  Iter {itn + 1:>3}/{n_iter} | loss={train_loss:.4f}"
                )

    return history


# ── Evaluation ────────────────────────────────────────────────────────────────

def evaluate_model(
    nlp: spacy.language.Language,
    eval_data: list[tuple[str, dict]],
) -> dict[str, float]:
    """Evaluate the model and return per-entity precision/recall/F1."""
    examples = [
        Example.from_dict(nlp.make_doc(text), annotations)
        for text, annotations in eval_data
    ]
    scores = nlp.evaluate(examples)
    return {
        "precision": scores["ents_p"],
        "recall":    scores["ents_r"],
        "f1":        scores["ents_f"],
        "per_type":  scores.get("ents_per_type", {}),
    }


def print_results_table(scores: dict[str, Any]) -> None:
    """Pretty-print evaluation results using Rich tables."""
    table = Table(title="NER Evaluation Results", show_header=True)
    table.add_column("Label",     style="cyan",  no_wrap=True)
    table.add_column("Precision", style="green", justify="right")
    table.add_column("Recall",    style="yellow", justify="right")
    table.add_column("F1",        style="bold magenta", justify="right")

    per_type = scores.get("per_type", {})
    for label in sorted(per_type.keys()):
        s = per_type[label]
        table.add_row(
            label,
            f"{s['p']:.4f}",
            f"{s['r']:.4f}",
            f"{s['f']:.4f}",
        )

    # Overall row
    table.add_row(
        "[bold]OVERALL[/bold]",
        f"{scores['precision']:.4f}",
        f"{scores['recall']:.4f}",
        f"[bold]{scores['f1']:.4f}[/bold]",
    )
    console.print(table)


# ── Saving ────────────────────────────────────────────────────────────────────

def save_model(nlp: spacy.language.Language, output_dir: str | Path) -> None:
    """Save the trained pipeline to disk."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    nlp.to_disk(output_dir)
    console.print(f"\n[bold green]Model saved to:[/bold green] {output_dir}")


def save_loss_history(history: dict[str, list[float]], output_dir: str | Path) -> None:
    """Persist training curves as JSON for later plotting."""
    output_dir = Path(output_dir)
    hist_path = output_dir / "training_history.json"
    with hist_path.open("w") as f:
        json.dump(history, f, indent=2)
    console.print(f"[green]Training history saved to:[/green] {hist_path}")


# ── DocBin export (for spaCy CLI training) ────────────────────────────────────

def export_docbin(
    data: list[tuple[str, dict]],
    output_path: str | Path,
    nlp: spacy.language.Language | None = None,
) -> None:
    """Export annotated data to spaCy's binary DocBin format.

    This is the format expected by `python -m spacy train config.cfg`.
    """
    if nlp is None:
        nlp = spacy.blank("en")

    db = DocBin()
    for text, annotations in data:
        doc = nlp.make_doc(text)
        ents = []
        for start, end, label in annotations["entities"]:
            span = doc.char_span(start, end, label=label)
            if span:
                ents.append(span)
        doc.ents = ents
        db.add(doc)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    db.to_disk(output_path)
    console.print(f"[green]DocBin saved to:[/green] {output_path}")


# ── CLI entry point ───────────────────────────────────────────────────────────

app = typer.Typer(add_completion=False)


@app.command()
def main(
    data: Path = typer.Option(
        Path("data/sample_train.json"),
        "--data", "-d",
        help="Path to annotated JSON training data",
    ),
    output: Path = typer.Option(
        Path("models/spacy_ner"),
        "--out", "-o",
        help="Directory to save the trained model",
    ),
    base_model: str = typer.Option(
        None,
        "--base-model", "-b",
        help="spaCy base model (e.g. en_core_web_sm). Blank if not set.",
    ),
    n_iter: int = typer.Option(30, "--n-iter", "-n", help="Training iterations"),
    dropout: float = typer.Option(0.35, "--dropout", help="Dropout rate (0–1)"),
    export_binary: bool = typer.Option(
        False, "--export-binary",
        help="Also export DocBin files for spaCy CLI training",
    ),
) -> None:
    """Train a custom spaCy NER model on business entities."""

    console.rule("[bold blue]spaCy Custom NER Training[/bold blue]")

    # 1. Load & split data
    all_data = load_training_data(data)
    train_data, dev_data = split_data(all_data)
    console.print(
        f"[green]Split:[/green] {len(train_data)} train / {len(dev_data)} dev"
    )

    # 2. (Optional) Export DocBin for spaCy config-based training
    if export_binary:
        export_docbin(train_data, "data/train.spacy")
        export_docbin(dev_data,   "data/dev.spacy")

    # 3. Build model
    nlp = build_model(base_model)

    # 4. Train
    history = train(nlp, train_data, dev_data, n_iter=n_iter, dropout=dropout)

    # 5. Final evaluation on held-out dev set
    console.rule("[bold]Final Evaluation[/bold]")
    final_scores = evaluate_model(nlp, dev_data)
    print_results_table(final_scores)

    # 6. Save
    save_model(nlp, output)
    save_loss_history(history, output)

    # 7. Quick sanity check on a test sentence
    console.rule("[bold]Sanity Check[/bold]")
    test_text = (
        "Anthropic released Claude 3 Opus in March 2024, "
        "priced at $15 per million input tokens."
    )
    doc = nlp(test_text)
    console.print(f"\nInput: [italic]{test_text}[/italic]\n")
    if doc.ents:
        for ent in doc.ents:
            console.print(f"  [{ent.label_:>10}]  '{ent.text}'")
    else:
        console.print("[yellow]No entities detected (model may need more training data)[/yellow]")


if __name__ == "__main__":
    app()
