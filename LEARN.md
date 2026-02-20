# LEARN.md — Named Entity Recognition Deep Dive

A complete self-study companion for this portfolio project. Read this alongside the code.

---

## Table of Contents

1. [Concept Overview](#1-concept-overview)
2. [Key Algorithms](#2-key-algorithms)
3. [Code Walkthrough](#3-code-walkthrough)
4. [Syntax Deep Dive](#4-syntax-deep-dive)
5. [Interview Questions](#5-interview-questions)
6. [Further Reading](#6-further-reading)

---

## 1. Concept Overview

### What is Named Entity Recognition?

Named Entity Recognition (NER) is the NLP task of locating and classifying named entities in text into predefined categories. It converts unstructured text into structured data.

```
Input:  "Apple Inc. reported revenue of $117.2 billion in Q1 2024."
Output: {Apple Inc. → COMPANY, $117.2 billion → MONEY, Q1 2024 → DATE}
```

NER is a **sequence labelling** problem: every token (word) in a sentence receives a label. The most common labelling scheme is **BIO tagging**:

```
Apple    → B-COMPANY   (Beginning of a COMPANY span)
Inc.     → I-COMPANY   (Inside a COMPANY span)
reported → O           (Outside any entity)
$117.2   → B-MONEY
billion  → I-MONEY
in       → O
Q1       → B-DATE
2024     → I-DATE
.        → O
```

The `B-` prefix marks the first token of an entity; `I-` marks continuation tokens; `O` means "not an entity".

### Real-World Applications

| Domain | Use Case | Entity Types |
|--------|----------|--------------|
| **Finance** | Extract company names, values, dates from earnings reports | ORG, MONEY, DATE |
| **Legal** | Identify parties, jurisdictions, case numbers in contracts | PERSON, ORG, LAW, DATE |
| **Healthcare** | Extract drug names, dosages, symptoms from medical notes | DRUG, DOSAGE, SYMPTOM, PERSON |
| **News/Media** | Populate knowledge graphs from articles | PERSON, ORG, GPE (location), EVENT |
| **E-commerce** | Parse product names, prices, brands from descriptions | PRODUCT, MONEY, BRAND |
| **Cybersecurity** | Extract IPs, CVEs, malware names from threat intel | IP, CVE, MALWARE, URL |
| **Recruitment** | Parse skills, companies, titles from CVs | SKILL, COMPANY, JOBTITLE, DATE |

### Why NER Matters for Data Science Clients

- **Information extraction at scale**: Automatically parse thousands of documents
- **Preprocessing for downstream tasks**: NER feeds into relation extraction, knowledge graphs, question answering
- **Search & retrieval**: Entity-aware search ("find all contracts mentioning Google")
- **Compliance**: Identify PII (names, SSNs, emails) for GDPR/HIPAA redaction

---

## 2. Key Algorithms

### 2.1 Rule-Based Systems (Baseline)

The simplest approach: match patterns using regular expressions or lookup dictionaries.

```python
# Example: regex-based MONEY extractor
import re
pattern = r'\$[\d,]+(?:\.\d+)?(?:\s+(?:million|billion|trillion))?'
matches = re.findall(pattern, text)
```

**Pros**: Fast, 100% deterministic, no training data needed.
**Cons**: Brittle, misses variation, high maintenance as vocabulary grows.

---

### 2.2 Conditional Random Fields (CRF)

CRF is a **discriminative probabilistic model** that considers the whole sequence when making predictions. Unlike a simple per-token classifier, CRF learns transition weights between adjacent labels (e.g., `I-COMPANY` rarely follows `B-DATE`).

**Objective function**:

```
P(y | x) = (1/Z(x)) · exp( Σ λ_k · f_k(y_{i-1}, y_i, x, i) )
```

Where:
- `y` = label sequence
- `x` = input token features (word, suffix, is_capitalised, POS tag, ...)
- `f_k` = feature functions (e.g., "current word ends in -ing AND label is VERB")
- `λ_k` = learned weights
- `Z(x)` = normalisation constant

**Training**: Maximum likelihood via L-BFGS, gradient descent.
**Inference**: Viterbi algorithm (dynamic programming) for the most likely label sequence.

**Feature engineering for CRF NER** (classic approach):
```python
features = {
    'word.lower':     word.lower(),
    'word.isupper':   word.isupper(),    # e.g. "IBM", "NASA"
    'word.istitle':   word.istitle(),    # e.g. "Apple", "Google"
    'word.isdigit':   word.isdigit(),
    'prefix-2':       word[:2],          # e.g. "$1" → MONEY
    'suffix-3':       word[-3:],         # e.g. "ion" for "billion"
    'prev_word':      prev_word.lower(),
    'next_word':      next_word.lower(),
    'pos_tag':        pos_tag,
}
```

---

### 2.3 BiLSTM-CRF (Deep Learning Standard Pre-Transformers)

Combines a **bidirectional LSTM** for contextual representations with a **CRF** output layer.

```
Input tokens → Embedding (word + char) → BiLSTM → CRF → Label sequence
```

**Why bidirectional?** An entity's label often depends on both what comes before AND after it. "Apple" could be COMPANY or a common noun — "Apple announced" vs "apple pie".

**Why add CRF on top of LSTM?** Pure LSTM softmax predictions are independent per token. CRF enforces valid tag sequences (e.g., `I-ORG` cannot follow `B-PER`).

**Character-level embeddings**: Capture morphological features (suffixes, capitalisation) that help identify rare or unseen entities.

```
"$15.99"
  ↓ char-level CNN/LSTM
  character embedding: [is_digit, has_$, has_decimal, ...]
  ↓
  combined with word embedding
  ↓
  BiLSTM → CRF
```

**Key papers**:
- Lample et al. (2016): *Neural Architectures for Named Entity Recognition* — introduced BiLSTM-CRF
- Ma & Hovy (2016): *End-to-end Sequence Labeling via Bi-directional LSTM-CNNs-CRF*

---

### 2.4 Transformer-Based NER (Current State-of-the-Art)

Pre-trained language models (BERT, RoBERTa, DeBERTa) revolutionised NER by providing **contextualised token embeddings** trained on billions of words.

**Architecture**:
```
Tokens → [CLS] w1 w2 w3 ... [SEP]
               ↓
       BERT (multi-layer self-attention)
               ↓
   Contextualised token embeddings (768-dim)
               ↓
       Linear classification head
               ↓
       BIO label per subword token
```

**Subword tokenisation challenge**: BERT uses WordPiece tokenisation which splits words:
```
"ChatGPT-4" → ["Chat", "##G", "##PT", "-", "4"]
```
During inference, subword predictions must be aggregated back to word-level entities. This is what the `aggregation_strategy` parameter controls in HuggingFace pipelines.

**Fine-tuning approach**:
1. Start with pretrained BERT weights (frozen or unfrozen)
2. Add a token classification head (Linear layer: 768 → num_labels)
3. Fine-tune on labelled NER data with cross-entropy loss
4. Use BIO labels: `[B-ORG, I-ORG, O, B-MONEY, ...]`

**Why transformers win**:
- Self-attention captures long-range dependencies ("The company, which was founded in Palo Alto, reported...")
- Pretrained on massive corpora — generalises to rare entities
- No manual feature engineering

---

### Algorithm Comparison

| | Rule-Based | CRF | BiLSTM-CRF | Transformer |
|--|------------|-----|------------|-------------|
| **Training data** | None | 1K–10K | 10K–100K | 1K–10K (fine-tune) |
| **F1 (CoNLL-2003)** | ~60–70% | ~85–88% | ~89–91% | ~91–93% |
| **Inference speed** | Very fast | Fast | Medium | Slow |
| **GPU required** | No | No | Optional | Recommended |
| **Handles unseen** | No | Limited | Moderate | Yes |
| **Custom labels** | Easy | Moderate | Hard | Moderate |

---

## 3. Code Walkthrough

### 3.1 `train_ner.py` — Training Pipeline

```python
# Data loading (train_ner.py:41)
def load_training_data(path):
    """
    Training data format: list of (text, {"entities": [(start, end, label)]})
    start/end are CHARACTER offsets, not token indices.
    spaCy internally aligns characters to tokens.
    """
```

The critical part is **entity alignment**:
```python
span = doc.char_span(start, end, label=label)
if span is None:
    raise ValueError(...)  # Entity boundary doesn't align to token boundary
```
This fails when your annotation spans are off-by-one (common mistake: trailing space included in span). Always verify with: `text[start:end]`.

```python
# Training loop (train_ner.py:134)
with nlp.select_pipes(enable="ner"):
    # Key: only update NER weights, keep tok2vec/other pipes frozen
    optimizer = nlp.begin_training()

    batches = minibatch(train_data, size=compounding(4.0, 32.0, 1.001))
    # compounding: batch grows from 4 → 32 (prevents optimizer cold-start)
```

**Why compounding batch sizes?** Small batches early in training provide noisy but frequent gradient updates (good for escaping local minima). Larger batches later provide stable, low-variance gradients (good for convergence).

```python
nlp.update(examples, drop=dropout, losses=losses, sgd=optimizer)
# drop=0.35 → randomly zero 35% of activations → prevents overfitting
```

### 3.2 `spacy_ner.py` — Inference Wrapper

```python
class SpacyNER:
    def predict(self, text: str) -> NERResult:
        doc = self.nlp(text)  # runs entire pipeline
        # doc.ents → tuple of Span objects with .label_, .start_char, .end_char
        entities = [self._span_to_entity(ent) for ent in doc.ents]
        return NERResult(text=text, entities=entities, model=self.model_name)

    def predict_batch(self, texts, batch_size=32):
        # nlp.pipe() is ~3x faster than calling nlp() in a loop
        # It uses internal batching and avoids Python loop overhead
        docs = self.nlp.pipe(texts, batch_size=batch_size)
```

**Why use `nlp.pipe()` instead of a loop?**
- Internally batches tokenisation for efficiency
- Better memory usage — yields Doc objects one at a time
- Can leverage multiprocessing with `n_process` parameter

### 3.3 `transformer_ner.py` — HuggingFace Wrapper

```python
class TransformerNER:
    def __init__(self, model_name_or_path, aggregation_strategy="simple"):
        # aggregation_strategy controls how subword tokens are merged:
        # "none"    → return raw subword predictions (B-ORG on "##G")
        # "simple"  → merge consecutive same-label subwords
        # "first"   → use the first subword's score
        # "average" → average scores across subwords
        # "max"     → use max score across subwords
```

**Lazy loading** is important for APIs and notebooks:
```python
self._pipeline = None  # don't load 400 MB on import

def _load(self):
    if self._pipeline is not None:
        return  # already loaded
    self._pipeline = pipeline("token-classification", ...)
```

**Device auto-detection**:
```python
if torch.cuda.is_available():
    return 0       # CUDA GPU
if torch.backends.mps.is_available():
    return "mps"   # Apple Silicon (M1/M2/M3)
return -1          # CPU
```

### 3.4 `api.py` — FastAPI Server

**Lifespan context manager** (replaces deprecated `startup`/`shutdown` events):
```python
@asynccontextmanager
async def lifespan(app: FastAPI):
    get_spacy()  # pre-warm spaCy model at startup
    yield        # app runs here
    # cleanup goes here
```

**Dependency injection via globals** (simple approach for a single-model server):
```python
_spacy_ner = None

def get_spacy():
    global _spacy_ner
    if _spacy_ner is None:  # lazy singleton
        _spacy_ner = SpacyNER(SPACY_MODEL_PATH)
    return _spacy_ner
```

For production with multiple workers, use FastAPI's `Depends()` with a proper singleton or model registry.

**Pydantic v2 validation**:
```python
class PredictRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=10_000)
    backend: Literal["spacy", "transformer"] = "spacy"

    @field_validator("text")
    @classmethod
    def no_blank_text(cls, v):
        if not v.strip():
            raise ValueError("text must not be blank")
        return v
```
Pydantic validates all input automatically before your route handler runs — no manual `if not text` checks needed.

---

## 4. Syntax Deep Dive

### 4.1 spaCy Patterns

```python
import spacy

# Loading
nlp = spacy.load("en_core_web_sm")           # pretrained model
nlp = spacy.blank("en")                      # empty pipeline, just tokeniser

# Processing
doc = nlp("Apple reported $10B in Q1 2024.")

# Tokens
for token in doc:
    print(token.text, token.pos_, token.dep_, token.is_stop)
    # Apple    PROPN  nsubj  False
    # reported VERB   ROOT   False

# Entities
for ent in doc.ents:
    print(ent.text, ent.label_, ent.start_char, ent.end_char)
    # Apple     ORG  0  5
    # Q1 2024   DATE 21 28

# Span creation from character offsets
span = doc.char_span(0, 5, label="COMPANY")  # returns None if misaligned

# DocBin — binary format for training data
from spacy.tokens import DocBin
db = DocBin()
doc.ents = [span]
db.add(doc)
db.to_disk("train.spacy")

# Training example
from spacy.training import Example
example = Example.from_dict(doc, {"entities": [(0, 5, "COMPANY")]})
nlp.update([example], losses={})

# Pipeline inspection
nlp.pipe_names         # ["tok2vec", "tagger", "ner"]
ner = nlp.get_pipe("ner")
ner.labels             # ("ORG", "PERSON", "GPE", ...)
ner.add_label("COMPANY")

# Displacy visualisation
from spacy import displacy
displacy.render(doc, style="ent")             # HTML output
displacy.serve(doc, style="dep", port=5000)  # browser server
```

### 4.2 HuggingFace Transformers Patterns

```python
from transformers import pipeline, AutoTokenizer, AutoModelForTokenClassification

# High-level pipeline (recommended for inference)
pipe = pipeline(
    task="token-classification",
    model="dslim/bert-base-NER",
    aggregation_strategy="simple",
    device=0,  # GPU; -1 = CPU; "mps" = Apple Silicon
)
results = pipe("Apple reported $10B in Q1 2024.")
# [{'entity_group': 'ORG', 'score': 0.99, 'word': 'Apple', 'start': 0, 'end': 5}]

# Low-level access (for fine-tuning)
tokenizer = AutoTokenizer.from_pretrained("bert-base-cased")
model = AutoModelForTokenClassification.from_pretrained(
    "bert-base-cased",
    num_labels=9,  # O, B-ORG, I-ORG, B-PER, I-PER, ...
)

# Tokenisation
inputs = tokenizer(
    "Apple reported $10B in Q1 2024.",
    return_tensors="pt",
    return_offsets_mapping=True,  # maps subwords back to char offsets
    truncation=True,
    max_length=512,
)

# Forward pass
outputs = model(**inputs)
logits = outputs.logits          # [batch, seq_len, num_labels]
predictions = logits.argmax(-1)  # [batch, seq_len]

# Datasets integration
from datasets import load_dataset
dataset = load_dataset("conll2003")

def tokenize_and_align_labels(examples):
    tokenized = tokenizer(
        examples["tokens"],
        truncation=True,
        is_split_into_words=True,  # input is pre-tokenized
    )
    labels = []
    for i, label in enumerate(examples["ner_tags"]):
        word_ids = tokenized.word_ids(batch_index=i)
        label_ids = []
        prev_word_idx = None
        for word_idx in word_ids:
            if word_idx is None:
                label_ids.append(-100)  # special tokens → ignore in loss
            elif word_idx != prev_word_idx:
                label_ids.append(label[word_idx])  # first subword → real label
            else:
                label_ids.append(-100)  # continuation subwords → ignore
            prev_word_idx = word_idx
        labels.append(label_ids)
    tokenized["labels"] = labels
    return tokenized

# Training with Trainer API
from transformers import TrainingArguments, Trainer

args = TrainingArguments(
    output_dir="./ner_model",
    num_train_epochs=3,
    per_device_train_batch_size=16,
    learning_rate=2e-5,
    weight_decay=0.01,
    evaluation_strategy="epoch",
)

trainer = Trainer(
    model=model,
    args=args,
    train_dataset=tokenized_datasets["train"],
    eval_dataset=tokenized_datasets["validation"],
    compute_metrics=compute_metrics,  # seqeval-based
)
trainer.train()
```

### 4.3 seqeval — NER Metrics

```python
from seqeval.metrics import classification_report, f1_score

# seqeval expects BIO-tagged string sequences (not integer IDs)
true_labels  = [["B-ORG", "I-ORG", "O", "B-MONEY", "I-MONEY"]]
pred_labels  = [["B-ORG", "I-ORG", "O", "B-MONEY", "O"      ]]

print(classification_report(true_labels, pred_labels))
# precision  recall  f1-score   support
# MONEY       1.00    0.50      0.67         1
# ORG         1.00    1.00      1.00         1

# IMPORTANT: seqeval uses strict span-level matching.
# Both start AND end must be correct. A partially correct span = wrong.
# This is stricter than token-level accuracy.
```

### 4.4 FastAPI Patterns

```python
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from contextlib import asynccontextmanager
from typing import Literal

app = FastAPI()

# Request schema with validation
class PredictRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=10_000)
    backend: Literal["spacy", "transformer"] = "spacy"

# Route
@app.post("/predict")
def predict(req: PredictRequest):
    # req.text is already validated and typed
    result = model.predict(req.text)
    return result.to_dict()

# Error handling
@app.get("/model/{name}")
def get_model(name: str):
    if name not in REGISTRY:
        raise HTTPException(status_code=404, detail=f"Model '{name}' not found")
    return REGISTRY[name]

# Background tasks (for async logging, etc.)
from fastapi import BackgroundTasks
@app.post("/predict")
def predict(req: PredictRequest, background_tasks: BackgroundTasks):
    result = model.predict(req.text)
    background_tasks.add_task(log_prediction, req.text, result)
    return result
```

---

## 5. Interview Questions

### Q1: What is the difference between NER and Part-of-Speech (POS) tagging?

**Answer**: Both are sequence labelling tasks, but they label different things. POS tagging assigns a grammatical category to each token (NOUN, VERB, ADJ, etc.) based primarily on local syntactic role. NER assigns semantic entity types to multi-token **spans** (ORG, PER, DATE) based on meaning. NER is harder because:
- Spans can be 1–10+ tokens long (entity boundary detection)
- Same word can be different entities depending on context ("Apple" the company vs fruit)
- Entity types require world knowledge (knowing "Elon Musk" is a person)

POS tagging is often used as a *feature* for NER (e.g., proper nouns are likely entities).

---

### Q2: Why do we use BIO tagging instead of simply labelling each token with its entity type?

**Answer**: Without BIO prefixes, we can't represent:
1. **Adjacent same-type entities**: "Apple Google Microsoft" — three separate COMPANY entities. Without B/I markers, this looks like one long span.
2. **Multi-token spans**: "New York City" — B-LOC + I-LOC + I-LOC tells us these three tokens form a single entity.

The B- (Beginning) tag signals the start of a new entity; I- (Inside) continues it; O (Outside) marks non-entities. Extensions like BIOES (Begin, Inside, Outside, End, Single) provide even finer-grained control and often improve model performance slightly.

---

### Q3: What is the "tokenisation alignment problem" with transformers and how is it solved?

**Answer**: BERT-style models use subword tokenisation (WordPiece/BPE), which splits words into pieces. "ChatGPT-4" becomes `["Chat", "##G", "##PT", "-", "4"]`. This creates a mismatch:
- Our gold labels are at the **word** level
- The model outputs predictions at the **subword** level

Solutions:
1. **Label only the first subword** (`B-PRODUCT` on "Chat", `O` on "##G", "##PT", "-", "4") — most common
2. **Label all subwords** the same — leads to I-tag without B-tag
3. **Post-hoc aggregation** (HuggingFace `aggregation_strategy`) — merge subword predictions back to word/span level

The HuggingFace pipeline's `aggregation_strategy="simple"` merges consecutive subwords with the same entity group into one span, using the score of the first subword.

---

### Q4: What causes misalignment errors in spaCy training data and how do you fix them?

**Answer**: `doc.char_span()` returns `None` when the character offsets don't align to token boundaries. Common causes:
1. **Off-by-one errors**: `text[0:9]` = "Apple Inc" but `text[0:10]` = "Apple Inc." (period included)
2. **Trailing/leading whitespace**: Annotation includes surrounding space
3. **Non-standard tokenisation**: Punctuation attached to words differently than expected

Debugging:
```python
# Always verify your spans
text = "Apple Inc. reported $10B."
print(repr(text[0:10]))  # 'Apple Inc.' ← correct
print(repr(text[0:9]))   # 'Apple Inc' ← missing period, may misalign
```

Fix: Use `doc.char_span(..., alignment_mode="expand")` to snap to the nearest valid boundary, or use annotation tools (Prodigy, Label Studio) that generate aligned spans automatically.

---

### Q5: How would you handle overlapping entities?

**Answer**: Standard NER models don't support overlapping spans — each token belongs to at most one entity. For overlapping cases (e.g., "New York City" is both a CITY and a STATE), options include:

1. **Prioritise one label**: Decide on precedence rules in annotation guidelines
2. **Nested NER**: Use specialised models/architectures (e.g., spaCy `SpanCategorizer`, SuAIL, BERT-MRC) that predict spans rather than per-token labels
3. **Multiple passes**: Run one model for each entity type independently
4. **Post-processing**: Run standard NER, then apply rule-based overrides for known overlapping patterns

spaCy's `SpanCategorizer` component (added in v3.3) specifically supports overlapping and nested span prediction.

---

### Q6: What's the difference between `precision`, `recall`, and `F1` in NER, and what does "strict" evaluation mean?

**Answer**:
- **Precision** = (Correctly predicted entities) / (All predicted entities) — "of what we found, how much was right?"
- **Recall** = (Correctly predicted entities) / (All gold entities) — "of what exists, how much did we find?"
- **F1** = harmonic mean of precision and recall = `2 * P * R / (P + R)`

**Strict evaluation** (seqeval default): A predicted entity is only considered correct if BOTH the span boundaries AND the entity type exactly match the gold annotation. A partially correct span (right type, wrong boundary) counts as a false positive and a false negative.

This is much harder than token-level accuracy. A model can achieve 95%+ token accuracy but 70% entity F1 on the same data.

---

### Q7: How would you train a production-grade NER model with limited labelled data?

**Answer**: Several strategies help when you have <500 labelled examples:

1. **Transfer learning**: Start from pretrained BERT/RoBERTa instead of training from scratch. Even 100-200 fine-tuning examples can give reasonable performance on similar-domain text.

2. **Few-shot learning**: Use LLMs (GPT-4, Claude) to generate synthetic training examples by prompting: "Generate 20 sentences containing COMPANY entities in the style of financial news."

3. **Distant supervision**: Bootstrap from gazetteers (lists of known companies, products) to auto-label unlabelled text, then manually correct errors.

4. **Active learning**: Use a partially trained model to identify the most *uncertain* examples for a human to label next (Prodigy implements this). You get more value per annotation hour.

5. **Data augmentation**: Replace entity surface forms with synonyms, insert entities in varied sentence templates.

6. **spaCy's `en_core_web_trf`**: The transformer-based spaCy model as a base gives better few-shot transfer than the `en_core_web_sm` base.

---

### Q8: How would you deploy this NER system to handle 1000 requests per second?

**Answer**:

**Horizontal scaling**:
```
Load Balancer → [FastAPI Worker 1] → spaCy model (in-process)
              → [FastAPI Worker 2] → spaCy model (in-process)
              → [FastAPI Worker N] → spaCy model (in-process)
```

**Key optimisations**:
1. **Pre-load models** at worker startup (not per-request) — already done in `api.py` lifespan
2. **Use spaCy for high-throughput** — ~2ms/text vs ~80ms for BERT; at 1000 RPS, BERT needs ~80 workers, spaCy needs ~2
3. **ONNX Runtime**: Export models to ONNX for 2–5x CPU speedup
   ```bash
   optimum-cli export onnx --model dslim/bert-base-NER onnx_model/
   ```
4. **Async I/O + sync inference**: FastAPI can run ML inference in a `ThreadPoolExecutor` to not block the event loop
5. **Batching**: Accumulate requests for 10–50ms and process in batches using `nlp.pipe()`
6. **uvicorn with Gunicorn**:
   ```bash
   gunicorn src.api:app -k uvicorn.workers.UvicornWorker -w 4
   ```

For transformer models at high throughput: consider **TorchServe**, **Triton Inference Server**, or **BentoML** for model serving with built-in batching.

---

### Q9: What evaluation metric should you report for a production NER system, and why might F1 be misleading?

**Answer**: Report **per-entity-type precision, recall, and F1** separately, not just micro-averaged F1.

**Why aggregate F1 misleads**:
- If MONEY entities appear 10x more than PRODUCT, a model that ignores PRODUCT can still get high overall F1
- Business stakeholders often care about different entity types differently (e.g., COMPANY accuracy is most important for a financial app)

**Also report**:
- **Partial match F1**: Count an entity as partially correct if it overlaps — useful for understanding boundary errors vs type errors
- **Confusion matrix at entity level**: Which labels is the model confusing? (COMPANY↔PRODUCT confusion is common)
- **Error breakdown**: boundary errors vs type errors vs missed entities vs hallucinations

**Business-relevant metrics**:
- Precision matters most for applications where false positives are expensive (compliance, legal)
- Recall matters most when missing entities is costly (medical diagnosis, fraud detection)

---

### Q10: Explain the spaCy training loop. Why does it disable other pipes during NER training?

**Answer**: The spaCy training loop in this project:

```python
with nlp.select_pipes(enable="ner"):   # ← this is the key line
    optimizer = nlp.begin_training()
    for iteration in range(n_iter):
        for batch in minibatch(train_data, ...):
            examples = [Example.from_dict(nlp.make_doc(text), annotations)
                        for text, annotations in batch]
            nlp.update(examples, drop=dropout, sgd=optimizer)
```

**Why disable other pipes?**
1. **Efficiency**: Running tok2vec, parser, tagger on every training batch wastes compute — we only need NER gradients
2. **Stability**: Backprop through the full pipeline would update shared components (like tok2vec) with NER-specific gradients, potentially degrading their general performance
3. **Isolation**: When updating a single component, you want its updates to be self-contained

If you're training a new pipeline from scratch (no pretrained weights), you'd train all components together. But when **fine-tuning** an existing model for a new entity type, disabling unrelated pipes is the right approach.

**`nlp.begin_training()`** initialises model weights (for blank models) and returns an optimiser (Adam by default with spaCy's internal scheduler). The optimiser instance maintains momentum, learning rate schedules, and gradient accumulators across the training loop.

---

## 6. Further Reading

### Papers

| Paper | Why Read It |
|-------|-------------|
| Lample et al. (2016): *Neural Architectures for NER* | The BiLSTM-CRF paper — foundational |
| Devlin et al. (2019): *BERT: Pre-training of Deep Bidirectional Transformers* | BERT architecture, pretraining, fine-tuning |
| Yamada et al. (2020): *LUKE: Deep Contextualized Entity Representations with Entity-aware Self-attention* | Entity-aware attention for NER/EL |
| Li et al. (2022): *Few-Shot Named Entity Recognition: An Empirical Baseline Study* | Few-shot NER survey and benchmarks |

### Courses & Tutorials

- **spaCy Course** (free): [course.spacy.io](https://course.spacy.io) — interactive, covers v3 API
- **HuggingFace NLP Course** (free): [huggingface.co/learn/nlp-course](https://huggingface.co/learn/nlp-course) — Chapter 7 covers token classification
- **Stanford CS224N**: *Natural Language Processing with Deep Learning* — lecture notes and slides free online

### Datasets & Benchmarks

| Dataset | Entities | Size | Access |
|---------|----------|------|--------|
| CoNLL-2003 | PER, ORG, LOC, MISC | 300K tokens | HuggingFace Hub |
| OntoNotes 5.0 | 18 types | 1.5M tokens | LDC (requires license) |
| Few-NERD | 66 fine-grained types | 188K sentences | HuggingFace Hub |
| WikiNEuRal | PER, ORG, LOC, MISC (9 languages) | 1.4M tokens | HuggingFace Hub |
| BC5CDR | Chemical, Disease | 1500 abstracts | BioCreative |

### Tools

| Tool | Purpose |
|------|---------|
| **Prodigy** (paid) | spaCy-native annotation with active learning |
| **Label Studio** (free) | General annotation, supports NER |
| **Doccano** (free) | Collaborative text annotation |
| **Argilla** (free) | ML-assisted labelling, integrates with HuggingFace |
| **Rubrix** (deprecated → Argilla) | Same as above |

### Pre-trained NER Models (HuggingFace Hub)

```python
# English, general domain
"dslim/bert-base-NER"                          # BERT, CoNLL-2003, 4 types
"Jean-Baptiste/roberta-large-ner-english"       # RoBERTa-large, 4 types, higher accuracy

# Multilingual
"Babelscape/wikineural-multilingual-ner"        # 9 languages

# Finance/business domain
"dbmdz/bert-large-cased-finetuned-conll03-english"  # German, strong baseline

# Biomedical
"d4data/biomedical-ner-all"                    # Drug, Disease, Gene, Species

# Custom fine-tuning starting point
"bert-base-cased"                               # Cased BERT, good for proper nouns
"roberta-base"                                  # RoBERTa, generally stronger baseline
```

---

*This document is designed to be read alongside the code. All code snippets reference the actual files in this project.*
