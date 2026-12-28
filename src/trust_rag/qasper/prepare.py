"""Stream normalized paper records into the existing project layout."""
from collections import Counter
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from ..storage import write_row
from .normalize import normalize_paper


def prepare(papers, destination: Path):
    destination.mkdir(parents=True, exist_ok=True)
    counts = Counter(papers=len(papers), paragraphs=0, questions=0, eligible=0)
    exclusions = Counter()
    with TemporaryDirectory(dir=destination) as tmp:
        temp = Path(tmp)
        with (temp / "paragraphs.jsonl").open("w", encoding="utf-8") as corpus, \
             (temp / "questions.jsonl").open("w", encoding="utf-8") as labels:
            for paper_id, paper in papers.items():
                rows, questions = normalize_paper(paper_id, paper)
                counts["paragraphs"] += len(rows)
                counts["questions"] += len(questions)
                for row in rows:
                    write_row(corpus, row)
                for question in questions:
                    write_row(labels, question)
                    if question["gold_groups"]:
                        counts["eligible"] += 1
                    else:
                        reasons = question["excluded_annotation_types"]
                        exclusions["+".join(reasons) or "no_annotations"] += 1
        summary = {**counts, "excluded_questions": dict(exclusions)}
        (temp / "ingestion.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        for file in temp.iterdir():
            file.replace(destination / file.name)
    return summary
