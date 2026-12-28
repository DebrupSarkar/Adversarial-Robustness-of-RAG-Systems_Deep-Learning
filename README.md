# Adversarial-Robustness-of-RAG-Systems-Deep-Learning

A reproducible retrieval benchmark for evaluating evidence retrieval on the
[QASPER](https://allenai.org/data/qasper) dataset. The project compares:

- **BM25**: a standard-library, paper-scoped lexical retriever.
- **BGE**: `BAAI/bge-small-en-v1.5` embeddings with a FAISS cosine-similarity
  index.

The benchmark ranks passages for each question, restricts candidates to the
question's paper, and reports Hit@K and mean Recall@K against the mapped
QASPER evidence annotations.

## Repository layout

```text
src/
  evaluate_retrieval.py       BM25/BGE evaluation CLI
  prepare_qasper.py           Convert QASPER archives or JSON files
  trust_rag/
    qasper/                   QASPER loading and normalization
    retrieval/                BM25, BGE, and FAISS implementations
    evaluation/               Scoring and run reporting
    storage.py                Output paths and JSONL helpers
tests/
  test_baseline.py            Unit and previous-run compatibility tests
outputs/qasper/               Prepared data and benchmark runs
run_project.sh                End-to-end project runner
test_project.sh               Unit tests plus a small smoke run
requirements.txt              General project dependencies
requirements-dense.txt        Optional BGE/FAISS dependencies
```

## Requirements

- Python 3.10 or newer
- Python 3.11 or 3.12 recommended for dense retrieval
- Bash (`run_project.sh` and `test_project.sh`)
- Internet access the first time the BGE model is downloaded
- Optional: a CUDA-compatible PyTorch setup for GPU dense retrieval

On Windows, run the Bash scripts through WSL or Git Bash.

## Setup

Clone the repository and enter it:

```bash
git clone https://github.com/DebrupSarkar/Adversarial-Robustness-of-RAG-Systems_Deep-Learning.git
cd Adversarial-Robustness-of-RAG-Systems_Deep-Learning
```

Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

For a BM25-only run, no third-party Python package is required. To run BGE,
install the dense dependencies:

```bash
python -m pip install -r requirements-dense.txt
```

The general dependency file is available for environments that need the
repository's broader PDF, document, PyTorch, and machine-learning stack:

```bash
python -m pip install -r requirements.txt
```

## Prepare the QASPER data

The benchmark uses QASPER v0.3.

Download the required archive(s) and place them in `data/`:

```text
data/
  qasper-train-dev-v0.3.tgz
  qasper-test-and-evaluator-v0.3.tgz  # Required only for test-split preparation
```

The archives can be obtained from the official
[QASPER dataset page](https://allenai.org/data/qasper). Extracted JSON files
are also supported:

```text
data/
  qasper-train-dev-v0.3.json
  qasper-test-v0.3.json
```

Prepare the train and development splits:

```bash
python src/prepare_qasper.py
```

This creates:

```text
outputs/qasper/train/
  paragraphs.jsonl
  questions.jsonl
  ingestion.json
outputs/qasper/dev/
  paragraphs.jsonl
  questions.jsonl
  ingestion.json
```

To prepare a custom split or location:

```bash
python src/prepare_qasper.py --split dev --data-dir data --output-dir outputs/qasper
python src/prepare_qasper.py --split test --data-dir data --output-dir outputs/qasper
```

Test data preparation is explicit and is not done by the default command.

## Quick start

Run the BM25 baseline:

```bash
bash run_project.sh --bm25
```

Run BM25 and BGE together:

```bash
bash run_project.sh
```

The runner reuses existing prepared files in `outputs/qasper/train/` and
`outputs/qasper/dev/`. It prepares them automatically if they are missing.
Dense dependencies are installed into `.venv` automatically when the runner
creates or detects a virtual environment.

Run a small end-to-end smoke test:

```bash
bash run_project.sh --bm25 --limit-papers 3
bash run_project.sh --limit-papers 3
```

## Running the scripts directly

Evaluate prepared development data with BM25:

```bash
PYTHONPATH=src python src/evaluate_retrieval.py \
  --split dev \
  --method bm25
```

Evaluate BGE or both methods:

```bash
PYTHONPATH=src python src/evaluate_retrieval.py --split dev --method bge
PYTHONPATH=src python src/evaluate_retrieval.py --split dev --method both
```

For a limited run:

```bash
PYTHONPATH=src python src/evaluate_retrieval.py \
  --split dev \
  --method both \
  --limit-papers 3 \
  --k 5 \
  --batch-size 16 \
  --device cpu
```

Use `--device cuda` when a CUDA-enabled PyTorch build is available.

## CLI options

### `run_project.sh`

```text
--bm25                         Run BM25 only; the default runs BM25 and BGE
--rebuild                      Rebuild prepared train/dev JSONL files
--limit-papers N               Evaluate at most the first N eligible papers
--batch-size N                 Passage/question encoding batch size
--k N                          Rank and score at top-K
--device cpu|cuda              Encoder device
-h, --help                     Print usage
```

Example:

```bash
bash run_project.sh --limit-papers 10 --k 10 --batch-size 8 --device cpu
```

### `evaluate_retrieval.py`

```text
--method bm25|bge|both
--split train|dev|test
--input-dir PATH
--limit-papers N
--k N
--batch-size N
--device DEVICE
```

## Tests

Run the unit suite:

```bash
python -m unittest discover -s tests -p 'test_*.py' -v
```

Run the unit suite and a three-paper BM25 smoke test:

```bash
bash test_project.sh
```

Run the unit suite and a three-paper dense smoke test:

```bash
bash test_project.sh --dense
```

The previous-QASPER-run compatibility test is skipped automatically when a
saved `outputs/qasper/dev/retrieval.jsonl` file is not present.

## Output

Each evaluation creates a uniquely named run directory:

```text
outputs/qasper/dev/runs/
  YYYYMMDDTHHMMSSZ-<run-id>/
    summary.json
    retrieval.jsonl
```

- `summary.json` contains the run settings and aggregate Hit@K/Recall@K metrics.
- `retrieval.jsonl` contains the paper ID, question ID, question text, ranked
  passage IDs, and recall for every eligible question.

Join a ranked passage ID to `paragraphs.jsonl` to retrieve its source text.
Joining by ID requires matching both `paper_id` and passage `id`.

Example:

```bash
find outputs/qasper/dev/runs -name summary.json -print
```

## Metrics

Search candidates are limited to the question's paper. A question is eligible
only when it has at least one complete, mapped, text-only evidence annotation.

- **Hit@K**: the percentage of eligible questions for which at least one ranked
  passage matches an eligible evidence annotation.
- **Mean Recall@K**: the mean fraction of evidence groups recovered at K.
- **Paired hits**: the overlap and differences between BM25 and BGE:
  `both_hit`, `bm25_only`, `bge_only`, and `both_miss`.

Duplicate paragraph occurrences are counted once per evidence item. These
scores evaluate evidence retrieval; they do not directly measure generated
answer accuracy or resistance to misleading or corrupted retrieved documents.

## Rebuilding data

Normally the prepared files should be reused. Rebuild the train and development
files explicitly with:

```bash
bash run_project.sh --bm25 --rebuild
```

Or run the preparation command directly:

```bash
python src/prepare_qasper.py
```

Keep test data out of normal development runs. Preparation of test data requires
an explicit `--split test`.
