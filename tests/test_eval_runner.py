import json
import sys
import tempfile
import unittest
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parents[1] / "eval"
if str(EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(EVAL_DIR))

from run_eval import (  # noqa: E402
    build_eval_query,
    next_eval_dir,
    parse_structured_answer,
    score_prediction,
    summarize_results,
)


class EvalRunnerTests(unittest.TestCase):
    def test_next_eval_dir_increments_from_existing_folders(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "eval_1").mkdir()
            (root / "eval_2").mkdir()
            (root / "notes").mkdir()

            created = next_eval_dir(root)
            self.assertEqual(created.name, "eval_3")
            self.assertTrue(created.is_dir())

    def test_build_eval_query_includes_expected_answer_type(self):
        query = build_eval_query(
            {"question": "How many departments?", "answer_type": "int"}
        )
        self.assertIn("Expected answer_type: int.", query)
        self.assertIn('"answer"', query)
        self.assertIn("Return exactly one JSON object and nothing else", query)
        self.assertIn("citations, filenames, and dates here", query)

    def test_build_eval_query_requires_canonical_list_values(self):
        query = build_eval_query(
            {"question": "Which meetings occurred?", "answer_type": "List[str]"}
        )
        self.assertIn("only the canonical requested value", query)
        self.assertIn("no filename, date, citation, type label, or explanation", query)

    def test_parse_structured_answer_coerces_types(self):
        val_int, notes_int, ok_int = parse_structured_answer(
            'Here is the result:\n```json\n{"answer": "7", "notes": "from graph"}\n```',
            "int",
        )
        self.assertTrue(ok_int)
        self.assertEqual(val_int, 7)
        self.assertEqual(notes_int, "from graph")

        val_list, _, ok_list = parse_structured_answer(
            '{"answer": ["Alice", " Bob "], "notes": "roster"}',
            "List[str]",
        )
        self.assertTrue(ok_list)
        self.assertEqual(val_list, ["Alice", "Bob"])

        val_bool, _, ok_bool = parse_structured_answer(
            '```json\n{"answer": false, "notes": "none"}\n```',
            "bool",
        )
        self.assertTrue(ok_bool)
        self.assertFalse(val_bool)

    def test_score_prediction_handles_lists_scalars_and_abstentions(self):
        list_score = score_prediction(["Alice", "Bob"], ["alice", "Carol"], "List[str]")
        self.assertFalse(list_score["exact_match"])
        self.assertEqual(list_score["precision"], 0.5)
        self.assertEqual(list_score["recall"], 0.5)
        self.assertEqual(list_score["f1"], 0.5)

        empty_score = score_prediction([], [], "List[str]")
        self.assertTrue(empty_score["exact_match"])
        self.assertEqual(empty_score["f1"], 1.0)

        abstain_score = score_prediction(None, 100, "int")
        self.assertTrue(abstain_score["abstained"])
        self.assertFalse(abstain_score["exact_match"])

        summary = summarize_results([
            {
                "category": "corpus_counts",
                "parse_ok": True,
                "score": {"exact_match": True, "abstained": False, "precision": 1.0, "recall": 1.0, "f1": 1.0},
                "tool_calls": [{"tool_name": "cypher_query"}],
                "stats": {"elapsed_seconds": 1.5, "input_tokens": 100, "output_tokens": 20, "model_calls": 2},
            }
        ])
        self.assertEqual(summary["exact_match_count"], 1)
        self.assertEqual(summary["tool_call_counts"], {"cypher_query": 1})

    def test_summary_counts_model_call_records(self):
        score = {
            "exact_match": True,
            "abstained": False,
            "precision": 1.0,
            "recall": 1.0,
            "f1": 1.0,
        }
        records = [
            {
                "category": "other",
                "parse_ok": True,
                "score": score,
                "tool_calls": [],
                "stats": {"model_calls": [{}, {}, {}]},
            },
            {
                "category": "other",
                "parse_ok": True,
                "score": score,
                "tool_calls": [],
                "stats": {"model_calls": 1},
            },
        ]

        summary = summarize_results(records)

        self.assertEqual(summary["avg_model_calls"], 2.0)


if __name__ == "__main__":
    unittest.main()
