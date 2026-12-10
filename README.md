<div align="center">

<h1>🧠 NER Model for Company Names, GOST and Product Names Detection</h1>

**Russian named-entity recognition for company names, GOST standard designators and product names**

A spaCy pipeline (`tok2vec` → `ner`) trained to label three entity types in Russian-language text: `COMPANY`, `GOST` and `PRODUCT`. The repository ships the trained pipeline, the two DocBin splits referenced by its config, and the training configuration — it does not ship a training script, an inference wrapper or an evaluation harness.

[![Python](https://img.shields.io/badge/Python-3-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![spaCy](https://img.shields.io/badge/spaCy-3.7-09A3D5?style=for-the-badge&logo=spacy&logoColor=white)](https://spacy.io/)
[![Pipeline](https://img.shields.io/badge/pipeline-tok2vec%20%C2%B7%20ner-4B8BBE?style=for-the-badge)](https://spacy.io/usage/processing-pipelines)
[![Language](https://img.shields.io/badge/language-Russian-1f6feb?style=for-the-badge)](https://spacy.io/models/ru)
[![Labels](https://img.shields.io/badge/labels-COMPANY%20%C2%B7%20GOST%20%C2%B7%20PRODUCT-6f42c1?style=for-the-badge)](#-entity-labels)
[![License](https://img.shields.io/badge/license-GPL--3.0-blue?style=for-the-badge&logo=gnu&logoColor=white)](LICENSE)

[Overview](#-what-this-is) · [Architecture](#-pipeline-architecture) · [Labels](#-entity-labels) · [Performance](#-measured-performance) · [Quick Start](#-quick-start) · [Gaps](#-known-gaps) · [License](#-license)

</div>

---

## 📑 Table of Contents

- [What This Is](#-what-this-is)
- [Pipeline Architecture](#-pipeline-architecture)
- [Project Structure](#-project-structure)
- [Entity Labels](#-entity-labels)
- [Measured Performance](#-measured-performance)
- [Training Configuration](#-training-configuration)
- [Quick Start](#-quick-start)
- [Verifying the Recorded Scores](#-verifying-the-recorded-scores)
- [Known Gaps](#-known-gaps)
- [License](#-license)

---

## 🧭 What This Is

The repository is a trained spaCy pipeline directory plus the material it was built from:

| Artifact | What it is |
| :-- | :-- |
| `model/` | Loadable spaCy pipeline: `tok2vec` + `ner`, language `ru` |
| `train.spacy` | Training split, spaCy `DocBin`, 41.9 KB |
| `dev.spacy` | Development split, spaCy `DocBin`, 13.4 KB |
| `config.cfg` | Training configuration with `train`/`dev` paths unset |
| `model/config.cfg` | The config spaCy stores inside the pipeline, pointing at `./train.spacy` and `./dev.spacy` |
| `recognition example.html` | Static displaCy export of 100 annotated sample documents |
| `requirements.txt` | A single pin: `spacy==3.7.5` |

There is no `.py` file anywhere in the tree. Training happened outside the repository and the result was uploaded as a binary pipeline, so the only record of how the model was produced is `config.cfg` and the pipeline metadata.

## 🗺️ Pipeline Architecture

```mermaid
flowchart TB
    IN["Input text"] --> TOK["Tokenizer<br/>model/tokenizer"]
    TOK --> T2V["tok2vec<br/>MultiHashEmbed + MaxoutWindowEncoder<br/>model/tok2vec/model"]
    T2V --> NER["TransitionBasedParser<br/>model/ner/model"]
    NER --> OUT["Entities<br/>COMPANY · GOST · PRODUCT"]

    CFG["config.cfg + meta.json"] -.-> TOK
    CFG -.-> T2V
    CFG -.-> NER

    TRAIN["train.spacy<br/>41.9 KB"] -.->|"training only"| T2V
    DEV["dev.spacy<br/>13.4 KB"] -.->|"evaluation only"| NER
```

`spacy.load()` on the `model/` directory reads `config.cfg` and `meta.json`, constructs the tokenizer, `tok2vec` and `ner` components, and loads the serialized weights from `model/tok2vec/model` and `model/ner/model`. The largest file in the repository, `model/tok2vec/model` at 34.1 MB uncompressed, is the serialized hash-embedding tables and window encoder; the transition parser is 170 KB. Inference requires no GPU and no static word vectors — the shipped vocabulary declares zero vectors.

## 📂 Project Structure

```text
.
├── config.cfg                     training config, train/dev paths unset
├── train.spacy                    training split, DocBin, 41.9 KB
├── dev.spacy                      development split, DocBin, 13.4 KB
├── requirements.txt               spacy==3.7.5
├── recognition example.html       displaCy export of 100 sample documents
├── model/                         loadable spaCy pipeline
│   ├── config.cfg                 same config, ./train.spacy + ./dev.spacy
│   ├── meta.json                  labels, versions, recorded dev scores
│   ├── ner/                       transition parser (170 KB)
│   ├── tok2vec/                   encoder weights (34.1 MB)
│   ├── tokenizer/                 tokenizer (79 KB)
│   └── vocab/                     strings table, empty vectors
└── LICENSE                        unmodified GNU GPL v3 text
```

## 🏷️ Entity Labels

`model/meta.json` declares exactly three labels; there are no others.

| Label | What the model marks | Recorded dev F1 |
| :-- | :-- | --: |
| `COMPANY` | Organisation and company names | 0.9252 |
| `GOST` | References to GOST state standards | 1.0000 |
| `PRODUCT` | Product and item names | 0.9091 |

The `GOST` score of 1.0000 comes from a development split that is 13.4 KB on disk. Treat it as a property of a small sample, not as evidence that standard designators are solved.

## 📊 Measured Performance

The previous repository description advertised 97% accuracy. No committed artifact supports that number, so it has been removed. The only performance record in the repository is the `performance` block that spaCy wrote into `model/meta.json` during training:

| Scope | Precision | Recall | F1 |
| :-- | --: | --: | --: |
| All entities | 0.9016 | 0.9402 | 0.9205 |
| `COMPANY` | 0.9067 | 0.9444 | 0.9252 |
| `PRODUCT` | 0.8889 | 0.9302 | 0.9091 |
| `GOST` | 1.0000 | 1.0000 | 1.0000 |

Read this as what it is: the best-model score on the training-time development split, recorded by the training process and never re-run. There is no held-out test set, no evaluation script and no report in the repository, so the figure cannot be reproduced from the tree as published.

## ⚙️ Training Configuration

Values below are read from `config.cfg`.

| Setting | Value |
| :-- | :-- |
| Language / pipeline | `ru` / `tok2vec` → `ner` |
| `max_steps` | 20,000 |
| `patience` | 1,600 |
| `eval_frequency` | 200 |
| `max_epochs` | 0 (step-bounded) |
| Dropout | 0.1 |
| Optimizer | Adam, `learn_rate` 0.001, `L2` 0.01, `grad_clip` 1.0 |
| Batch schedule | `batch_by_words`, 100 → 1,000, compound 1.001 |
| tok2vec | `MultiHashEmbed` (rows 5000/1000/2500/2500) + `MaxoutWindowEncoder`, width 256, depth 8 |
| NER head | `TransitionBasedParser`, hidden width 64, maxout 2 |
| Score weights | `ents_f` 1.0, precision and recall 0.0 |

One inconsistency is visible without training anything: `config.cfg` sets `include_static_vectors = true`, while `model/vocab/vectors.cfg` is `{"mode":"default"}` and `meta.json` reports `width: 0, vectors: 0, keys: 0`. The shipped pipeline carries no static vectors.

## 🚀 Quick Start

```bash
pip install -r requirements.txt
```

The pin is `spacy==3.7.5`, and the pipeline metadata declares a compatible range of `>=3.7.5,<3.8.0`, so install inside the 3.7 series.

```python
import spacy

nlp = spacy.load("model")        # the pipeline directory committed in this repository
doc = nlp(text)                  # text = your Russian-language input

for ent in doc.ents:
    print(ent.label_, ent.text)
```

Load the directory, not a `.spacy` file: `spacy.load("model")` reads `config.cfg` and `meta.json` from it. The repository ships no CLI and no service wrapper, so batch processing, input decoding and output serialisation are yours to write.

## 🔍 Verifying the Recorded Scores

Everything above can be checked against two files without running the model:

```bash
python -c "import json; m=json.load(open('model/meta.json')); print(m['labels']['ner']); print(m['performance']['ents_f'])"
python -c "import spacy; nlp=spacy.load('model'); print(nlp.pipe_names); print(nlp.meta['labels']['ner'])"
```

The first prints the recorded label set and F-score; the second confirms that the pipeline loads and exposes the same components and labels. Recomputing the scores is not possible without writing an evaluation loop — `dev.spacy` is a `DocBin` of gold annotations, and nothing in the repository reads it.

## ⚠️ Known Gaps

- **No source code.** Training, inference and evaluation exist only as descriptions. The three commits in the repository are an initial commit, a README edit and an upload, all dated 2024-06-13.
- **Unverifiable accuracy claim.** The 97% figure in the old description is not backed by any artifact; the committed metadata records 0.9205 F1 on a development split.
- **No evaluation harness.** `dev.spacy` is committed but no code consumes it, so the recorded scores cannot be reproduced.
- **Small splits.** 41.9 KB of training data and 13.4 KB of development data produce wide confidence intervals; per-label scores, especially `GOST` at 1.0000, are sample properties rather than generalisation evidence.
- **Config and artifact disagree on vectors.** `include_static_vectors = true` in `config.cfg`, zero vectors in the shipped pipeline.
- **Stale paths inside the pipeline config.** `model/config.cfg` points at `./train.spacy` and `./dev.spacy` relative to the model directory, where neither file exists, so re-training from that config fails until the paths are rewritten.
- **Absolute build path in a tracked file.** `recognition example.html` is a displaCy export whose document headings embed the absolute Windows path of the machine that produced it. The file also renders sample texts; it is illustrative output, not a dataset.
- **Retired clone URL.** The old README cloned from an account path that no longer serves the repository; this README uses relative paths and the repository itself.
- **No CI, tests or packaging.** Nothing validates that the pipeline loads on a clean install.

## 📄 License

[GPL-3.0](LICENSE). The `LICENSE` file is the unmodified GNU General Public License, version 3, dated 29 June 2007. It carries no added copyright line, and `model/meta.json` leaves `author`, `email` and `url` empty, so the repository states the license but not the copyright holder. Redistribution and derivative works are governed by GPL-3.0, including its source-availability terms for the covered work.
