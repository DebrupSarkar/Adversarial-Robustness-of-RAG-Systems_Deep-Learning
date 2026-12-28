"""Aggregate scores and persist one completed run in a separate directory."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4
from datetime import datetime, timezone
from collections import defaultdict
from .metrics import paired, summarize
from ..storage import write_row


def save_run(results, directory, settings):
    directory.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    target = directory / f"{stamp}-{uuid4().hex[:6]}"
    scores = defaultdict(list)
    with TemporaryDirectory(dir=directory) as tmp:
        work = Path(tmp)
        with (work / "retrieval.jsonl").open("w", encoding="utf-8") as stream:
            for row in results:
                write_row(stream, row)
                for name, result in row["methods"].items():
                    scores[name].append(result["recall"])
        if not scores:
            raise ValueError("No results to report.")
        summary = {**settings, "questions": len(next(iter(scores.values()))),
                   "metrics": {name: summarize(values) for name, values in scores.items()}}
        if "bm25" in scores and "bge" in scores:
            summary["paired_hits"] = paired(scores["bm25"], scores["bge"])
        (work / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        work.rename(target)
    return summary, target
