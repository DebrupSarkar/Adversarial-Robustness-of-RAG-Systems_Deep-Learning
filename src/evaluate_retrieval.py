"""Evaluate BM25 and/or BGE on prepared QASPER paragraphs without reading raw archives."""
import argparse
from functools import partial
from pathlib import Path

from trust_rag.evaluation.benchmark import evaluate_paper, paper_batches
from trust_rag.evaluation.report import save_run
from trust_rag.retrieval.bm25 import BM25
from trust_rag.retrieval.bge import BGEEncoder, MODEL
from trust_rag.retrieval.vector_index import FaissIndex
from trust_rag.storage import OUTPUT, read_rows


def run(batches, factories, k):
    for i, (passages, questions) in enumerate(batches, start=1):
        if i == 1 or i % 10 == 0:
            print(f"Evaluating paper {i} ...", flush=True)
        yield from evaluate_paper(passages, questions, factories, k)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=["bm25", "bge", "both"], default="bm25")
    parser.add_argument("--split", choices=["train", "dev", "test"], default="dev")
    parser.add_argument("--input-dir", type=Path, default=OUTPUT)
    parser.add_argument("--limit-papers", type=int)
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()
    if min(args.k, args.batch_size) <= 0 or (args.limit_papers is not None and args.limit_papers <= 0):
        parser.error("k, batch size and paper limit must be positive.")
    path = args.input_dir / args.split
    for name in ("paragraphs.jsonl", "questions.jsonl"):
        if not (path / name).is_file():
            parser.error(f"Missing {path / name}. Run prepare_qasper.py for this split.")
    factories = {}
    settings = {"split": args.split, "k": args.k, "scope": "within-paper",
                "limit_papers": args.limit_papers}
    if args.method in ("bm25", "both"):
        factories["bm25"] = BM25
    if args.method in ("bge", "both"):
        print(f"Loading {MODEL} on {args.device} ...", flush=True)
        try:
            import faiss  # Check the optional search dependency before downloading the model.
            encoder = BGEEncoder(args.batch_size, args.device)
        except ImportError as exc:
            parser.error(f"{exc}. Install requirements-dense.txt in this Python environment.")
        factories["bge"] = partial(FaissIndex, encoder=encoder)
        settings["encoder"] = MODEL
    batches = paper_batches(read_rows(path / "paragraphs.jsonl"),
                            read_rows(path / "questions.jsonl"), args.limit_papers)
    summary, location = save_run(run(batches, factories, args.k), path / "runs", settings)
    print(f"{args.split} | {summary['questions']} eligible questions | within-paper")
    for name, result in summary["metrics"].items():
        print(f"{name.upper()} | Hit@{args.k}: {result['hit_rate_at_k']:.2%} "
              f"({result['hits']} hits) | Mean Recall@{args.k}: {result['mean_recall_at_k']:.2%}")
    if "paired_hits" in summary:
        print("Paired hits:", summary["paired_hits"])
    print(f"Results: {location}")


if __name__ == "__main__":
    main()
