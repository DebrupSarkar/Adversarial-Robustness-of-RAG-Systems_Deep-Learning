"""Translate QASPER v0.3 records into text passages and evidence annotations."""
from collections import defaultdict
import unicodedata

def clean(text):
    return " ".join(unicodedata.normalize("NFKC", text or "").split())


def paragraphs(paper_id, paper):
    for i, section in enumerate(paper["full_text"] or []):
        for j, raw in enumerate(section.get("paragraphs") or []):
            text = clean(raw)
            if text and not text.startswith("FLOAT SELECTED"):
                yield {"id": f"{paper_id}:s{i}:p{j}", "paper_id": paper_id,
                       "title": paper.get("title"), "section": section.get("section_name"),
                       "text": text}


def gold_groups(annotations, lookup):
    """Keep complete text-only annotations. Each gold paragraph can have
    multiple identical occurrences. A match at any occurrence counts once.
    """
    groups = []
    reasons = set()
    for annotation in annotations:
        answer = annotation["answer"]
        if answer.get("unanswerable"):
            reasons.add("unanswerable")
            continue
        evidence = list(dict.fromkeys(clean(s) for s in answer.get("evidence") or [] if clean(s)))
        if not evidence:
            reasons.add("no_evidence")
        elif any(s.startswith("FLOAT SELECTED") for s in evidence):
            reasons.add("requires_figure_or_table")
        elif any(s not in lookup for s in evidence):
            reasons.add("unmatched_evidence")
        else:
            groups.append([lookup[s] for s in evidence])
    return groups, sorted(reasons)


def normalize_paper(paper_id, paper):
    rows = list(paragraphs(paper_id, paper))
    lookup = defaultdict(list)
    for row in rows:
        lookup[row["text"]].append(row["id"])
    questions = []
    for qa in paper["qas"]:
        annotations = qa.get("answers") or []
        groups, reasons = gold_groups(annotations, lookup)
        questions.append({"paper_id": paper_id, "question_id": qa["question_id"],
                          "question": clean(qa["question"]), "answers": annotations,
                          "gold_groups": groups, "excluded_annotation_types": reasons})
    return rows, questions
