# Trust-RAG retrieval benchmark

Extract into your project root. Use Python 3.11 or 3.12 in a virtual environment. Run the commands below from the project root.

## Resume from your BM25 run

1. Run `python3 tests/test_baseline.py -v`. The previous-run test compares the ranking and evidence recall of every eligible development question with the original retrieval.jsonl. It skips when the original results are absent.
2. Run `python3 src/evaluate_retrieval.py --method bm25` for a standard-library-only baseline.
3. Install optional dependencies with `python3 -m pip install -r requirements-dense.txt`. The first BGE run downloads the model from Hugging Face. A local tokenizer alone is insufficient.
4. Try `python3 src/evaluate_retrieval.py --method both --limit-papers 3` to verify the installation. For the full dev comparison, omit the limit.
5. Inspect summary.json and retrieval.jsonl in the printed run directory. Each run writes into a new folder inside outputs/qasper/dev/runs/. Each question has ranked passage IDs and recall for each method. Join passage IDs to paragraphs.jsonl for the actual text.

## Starting from archives

Only when rebuilding processed inputs, run `python3 src/prepare_qasper.py` with QASPER v0.3 archives in data/. This refreshes the train and dev paragraphs and questions. The previous baseline summary and retrieval files remain historical. Keep test reserved for final evaluation. Preparing test requires an explicit --split test.

## Responsibilities

- qasper/source.py reads raw splits. qasper/normalize.py maps each annotation to paragraph IDs. qasper/prepare.py creates the processed files.
- retrieval/interfaces.py defines the search and encoder contracts. bm25.py ranks by keywords. bge.py embeds batches and applies the retrieval instruction to questions. vector_index.py searches normalized vectors with FAISS.
- evaluation/benchmark.py provides the same candidate set and question strings to each retriever. metrics.py scores results. report.py stores outputs. The two CLI files select the components.
- The reference answers stay in questions.jsonl. Both search methods receive only paragraph IDs, paragraph text and question strings.

## Reading the numbers

Search is restricted to the question's paper. An eligible question needs at least one complete, mapped, text-only annotation. Hit@k counts questions with at least one match in any eligible annotation. Recall@k averages the proportion of evidence paragraphs found per annotation, then across questions. Identical occurrences count once per evidence item. The paired counts show which method found a match, including questions missed by both.

These scores measure clean evidence retrieval. They do not measure generated answer accuracy or resistance to misleading uploads. BGE uses the encoder's default truncation for long paragraphs. BM25 uses the full text. The current benchmark builds transient per-paper indexes and re-encodes on each dense run.
