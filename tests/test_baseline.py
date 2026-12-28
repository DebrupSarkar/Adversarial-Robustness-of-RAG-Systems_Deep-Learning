"""Check compatibility against a previous run when available, without loading BGE."""
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from trust_rag.evaluation.benchmark import evaluate_paper, paper_batches
from trust_rag.evaluation.metrics import paired, recall
from trust_rag.retrieval.bm25 import BM25
from trust_rag.storage import OUTPUT, read_rows

DEV = OUTPUT / "dev"


class RegressionTests(unittest.TestCase):
    def test_repeated_evidence_and_multiple_annotators(self):
        refs = [[["a", "duplicate"], ["b"]], [["c"]]]
        self.assertEqual(recall(["a", "duplicate"], refs), 0.25)
        self.assertEqual(recall(["duplicate", "b", "c"], refs), 1.0)

    def test_paired_counts(self):
        self.assertEqual(paired([1, 0, .5, 0], [.2, .5, 0, 0]),
                         {"both_hit": 1, "bm25_only": 1, "bge_only": 1, "both_miss": 1})

    @unittest.skipUnless((DEV / "retrieval.jsonl").is_file(), "No original dev results here")
    def test_previous_dev_run(self):
        k = json.loads((DEV / "summary.json").read_text())["k"]
        prior = {(r["paper_id"], r["question_id"]): r for r in read_rows(DEV / "retrieval.jsonl")}
        self.assertTrue(prior)
        batches = paper_batches(read_rows(DEV / "paragraphs.jsonl"), read_rows(DEV / "questions.jsonl"))
        for passages, questions in batches:
            for row in evaluate_paper(passages, questions, {"bm25": BM25}, k):
                old = prior.pop((row["paper_id"], row["question_id"]))
                current = row["methods"]["bm25"]
                self.assertEqual(current["ranked_ids"], old["ranked_ids"])
                self.assertAlmostEqual(current["recall"], old["recall"])
        self.assertFalse(prior)


if __name__ == "__main__":
    unittest.main()
