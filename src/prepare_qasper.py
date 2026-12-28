"""Optional: prepare QASPER files from scratch, without running retrieval."""
import argparse
import json
from pathlib import Path
from trust_rag.qasper.source import read_split
from trust_rag.qasper.prepare import prepare
from trust_rag.storage import ROOT, OUTPUT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument("--split", choices=["train", "dev", "test"])
    args = parser.parse_args()
    seen = set()
    for split in ([args.split] if args.split else ["train", "dev"]):
        papers = read_split(args.data_dir, split)
        if seen.intersection(papers):
            parser.error("Overlapping paper IDs across input splits.")
        seen.update(papers)
        summary = prepare(papers, args.output_dir / split)
        print(split, json.dumps(summary, indent=2))
        del papers


if __name__ == "__main__":
    main()
