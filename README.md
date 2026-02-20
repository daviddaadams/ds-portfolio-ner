# Named Entity Recognition — Portfolio Project

![Python](https://img.shields.io/badge/Python-3.11%2B-blue?logo=python&logoColor=white)
![spaCy](https://img.shields.io/badge/spaCy-3.7%2B-09A3D5?logo=spacy&logoColor=white)
![HuggingFace](https://img.shields.io/badge/HuggingFace-Transformers-orange?logo=huggingface&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.110%2B-009688?logo=fastapi&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)

End-to-end Named Entity Recognition system demonstrating custom model training with **spaCy v3**, transformer fine-tuning via **HuggingFace**, and production deployment via **FastAPI**. Built as a showcase of practical NLP engineering for freelance data science clients.

---

## What It Does

Extracts structured information from unstructured business text:

```
Input:  "Apple Inc. reported revenue of $117.2 billion in Q1 2024."

Output:
  [   COMPANY]  'Apple Inc.'      (0:10)
  [     MONEY]  '$117.2 billion'  (31:44)
  [      DATE]  'Q1 2024'         (48:55)
```

**Entity Types Supported**

| Label | Description | Example |
|-------|-------------|---------|
| `COMPANY` | Organization names | Apple Inc., OpenAI, AWS |
| `PRODUCT` | Named products & software | iPhone 15, Windows 11, ChatGPT-4 |
| `MONEY` | Monetary values | $117.2 billion, $0.01/1K tokens |
| `DATE` | Temporal expressions | Q1 2024, October 5 2021, fiscal year 2023 |

---

## Project Structure

```
ds-portfolio-ner/
├── src/
│   ├── train_ner.py          # Custom spaCy training pipeline
│   ├── spacy_ner.py          # spaCy inference wrapper
│   ├── transformer_ner.py    # HuggingFace transformer wrapper
│   └── api.py                # FastAPI REST server
├── notebooks/
│   └── exploration.ipynb     # EDA, model comparison, visualisations
├── data/
│   ├── sample_train.json     # 50 annotated training examples
│   ├── sample_conll.txt      # Same data in CoNLL BIO format
│   ├── sample_entities.json  # Annotated examples with metadata
│   └── README.md             # Data sourcing & annotation guide
├── models/                   # Trained model output (git-ignored)
├── requirements.txt
├── README.md
└── LEARN.md                  # Deep-dive teaching companion
```

---

## Quick Start

### 1. Install dependencies

```bash
# Create virtual environment
python -m venv .venv && source .venv/bin/activate

# Install requirements
pip install -r requirements.txt

# Download spaCy English model
python -m spacy download en_core_web_sm
```

### 2. Train a custom model

```bash
# Train with defaults (30 iterations, blank base model)
python src/train_ner.py

# Train on top of en_core_web_sm, 50 iterations
python src/train_ner.py --base-model en_core_web_sm --n-iter 50

# Full options
python src/train_ner.py --help
```

Training output goes to `models/spacy_ner/` and includes:
- Trained pipeline (loadable with `spacy.load(...)`)
- `training_history.json` — loss and F1 curves

### 3. Run inference

**Python API**

```python
from src.spacy_ner import SpacyNER

# spaCy pretrained
ner = SpacyNER("en_core_web_sm")
result = ner.predict("Apple released iOS 18 for $0 in September 2024.")
for ent in result.entities:
    print(ent.label, ent.text)

# Custom trained model
ner = SpacyNER("models/spacy_ner")
results = ner.predict_batch(["text 1", "text 2", ...])
```

```python
from src.transformer_ner import TransformerNER

ner = TransformerNER()  # dslim/bert-base-NER (auto-downloads ~400 MB)
result = ner.predict("Elon Musk founded SpaceX in 2002.")
for ent in result.entities:
    print(f"{ent.label}: {ent.text!r}  ({ent.score:.1%})")
```

**Command line**

```bash
python src/spacy_ner.py --model en_core_web_sm --text "Tesla stock rose 5% in Q3 2024."
python src/transformer_ner.py --text "Anthropic raised $2.75B from Google."
```

### 4. Start the REST API

```bash
uvicorn src.api:app --reload
```

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | Welcome & model info |
| `/health` | GET | Liveness probe |
| `/labels` | GET | Entity labels per backend |
| `/predict` | POST | Single text NER |
| `/predict/batch` | POST | Multi-text NER (up to 100) |
| `/predict/compare` | POST | Side-by-side spaCy vs transformer |

**Example request**

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "Anthropic raised $2.75B from Google in October 2023.", "backend": "spacy"}'
```

```json
{
  "text": "Anthropic raised $2.75B from Google in October 2023.",
  "entities": [
    {"text": "Anthropic", "label": "COMPANY", "start_char": 0,  "end_char": 9},
    {"text": "Google",    "label": "COMPANY", "start_char": 35, "end_char": 41},
    {"text": "October 2023", "label": "DATE", "start_char": 45, "end_char": 57}
  ],
  "entity_count": 3,
  "latency_ms": 2.4
}
```

Interactive docs: [http://localhost:8000/docs](http://localhost:8000/docs)

### 5. Explore the notebook

```bash
jupyter notebook notebooks/exploration.ipynb
```

Covers:
- Entity label distribution analysis
- spaCy visualisation with displacy
- spaCy vs transformer side-by-side comparison
- Latency benchmarks
- Training curve plots

---

## Model Performance

| Model | Precision | Recall | F1 | Latency |
|-------|-----------|--------|----|---------|
| spaCy blank (custom trained) | ~0.72 | ~0.68 | ~0.70 | ~1 ms |
| en_core_web_sm (pretrained) | — | — | CoNLL ≈ 85% | ~2 ms |
| dslim/bert-base-NER | — | — | CoNLL ≈ 91% | ~80 ms |

> Custom model performance scales with training data size. 50 examples is a demonstration; production models typically use 1000+ annotated sentences per entity type.

---

## Extending This Project

**Add new entity types**

1. Update `LABELS` in `train_ner.py`
2. Annotate training data with new labels
3. Re-run `python src/train_ner.py`

**Use a larger base model**

```bash
python -m spacy download en_core_web_trf   # ~500 MB transformer-based
python src/train_ner.py --base-model en_core_web_trf
```

**Switch transformer model**

```python
# More accurate, English-only
ner = TransformerNER("Jean-Baptiste/roberta-large-ner-english")

# Multilingual
ner = TransformerNER("Babelscape/wikineural-multilingual-ner")
```

**Export to ONNX for faster CPU inference**

```bash
python -m spacy package models/spacy_ner packages/ --build wheel
optimum-cli export onnx --model dslim/bert-base-NER onnx_model/
```

---

## Data

Training data in `data/sample_train.json`:
- 50 business/tech sentences, hand-annotated
- Covers 4 entity types: COMPANY, PRODUCT, MONEY, DATE
- ~195 entity spans total

For larger datasets:

```python
from datasets import load_dataset

# CoNLL-2003 (gold standard benchmark)
dataset = load_dataset("conll2003")

# Few-NERD (66 fine-grained types)
dataset = load_dataset("DFKI-SLT/few-nerd", "supervised")
```

---

## Tech Stack

- **spaCy 3.7** — Industrial-strength NLP, custom training loop
- **HuggingFace Transformers** — BERT/RoBERTa token classification
- **FastAPI + Pydantic v2** — Typed REST API with auto-generated docs
- **Rich** — Beautiful terminal output
- **Typer** — CLI interface with `--help`
- **seqeval** — NER-specific F1, precision, recall metrics
- **Jupyter + Plotly/Seaborn** — Interactive exploration

---

## Learning Resource

See [LEARN.md](LEARN.md) for a complete teaching companion:
- NER concept overview & real-world applications
- Algorithm deep-dives (CRF, BiLSTM-CRF, Transformers)
- Annotated code walkthrough
- spaCy and HuggingFace syntax patterns
- 10 interview questions with detailed answers
- Further reading (papers, courses, tools)

---

## License

MIT — use freely for commercial and personal projects.
