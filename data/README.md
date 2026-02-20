# Data Directory

## Included Datasets

### `sample_train.json`
50 hand-annotated business/tech sentences with four entity types:
- **COMPANY** — Organization names (Apple, Microsoft, Anthropic)
- **PRODUCT** — Named products and software (iPhone 15, Windows 11, ChatGPT-4)
- **MONEY** — Monetary values ($117.2 billion, $0.10/hour)
- **DATE** — Temporal expressions (Q1 2024, October 5 2021, fiscal year 2023)

**Format** (spaCy-compatible JSON):
```json
{
  "text": "Apple Inc. reported revenue of $117.2 billion in Q1 2024.",
  "entities": [
    {"start": 0,  "end": 10, "label": "COMPANY"},
    {"start": 31, "end": 44, "label": "MONEY"},
    {"start": 48, "end": 55, "label": "DATE"}
  ]
}
```

### `sample_conll.txt`
Same data in CoNLL-2003 BIO format (one token per line, blank lines = sentence boundaries).

**Format:**
```
Apple B-COMPANY
Inc.  I-COMPANY
...   O
```

---

## Getting Larger Datasets

### CoNLL-2003 (Gold Standard for NER)
The standard benchmark for NER research. Contains ~300k tokens with PER, ORG, LOC, MISC labels.

```bash
# Via HuggingFace Datasets (easiest)
pip install datasets
python -c "from datasets import load_dataset; ds = load_dataset('conll2003'); print(ds)"
```

### OntoNotes 5.0
Richer label set (18 entity types). Available via LDC or through spaCy:
```bash
python -m spacy convert /path/to/ontonotes/train.conllu ./data/
```

### Few-NERD
Fine-grained NER with 66 entity types. Available on HuggingFace:
```python
from datasets import load_dataset
dataset = load_dataset("DFKI-SLT/few-nerd", "supervised")
```

### WikiNEuRal
Multilingual NER dataset from Wikipedia:
```python
dataset = load_dataset("Babelscape/wikineural", "en")
```

---

## Annotation Tools

For labeling your own domain-specific data:

| Tool | Best For | URL |
|------|----------|-----|
| **Label Studio** | General purpose, self-hosted | labelstud.io |
| **Prodigy** | spaCy integration, active learning | prodi.gy |
| **Doccano** | Free, collaborative | github.com/doccano/doccano |
| **INCEpTION** | Academic/research | inception-project.github.io |

### Prodigy NER Annotation Example
```bash
# Install prodigy (paid)
pip install prodigy

# Start annotation
prodigy ner.manual my_dataset blank:en ./texts.jsonl \
  --label COMPANY,PRODUCT,MONEY,DATE
```

---

## Data Splits

For training, use an 80/10/10 train/dev/test split:

```python
from sklearn.model_selection import train_test_split
import json

with open("sample_train.json") as f:
    data = json.load(f)

train, temp = train_test_split(data, test_size=0.2, random_state=42)
dev, test   = train_test_split(temp, test_size=0.5, random_state=42)
```

---

## Entity Distribution in sample_train.json

| Label   | Count |
|---------|-------|
| COMPANY | ~55   |
| PRODUCT | ~30   |
| MONEY   | ~60   |
| DATE    | ~50   |

*Run `python src/evaluate.py --data-stats` to get exact counts.*
