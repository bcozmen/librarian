import json
import unittest

from librarian.tools.default import (
    DEFAULT_TOOLS,
    calculate,
    compare_lists,
    count_items,
    extract_field,
    filter_by_date_range,
    group_and_count,
    resolve_date_range,
)


class ListToolsTests(unittest.TestCase):
    def test_count_items_counts_total_and_unique_case_insensitively(self):
        result = json.loads(
            count_items.invoke(
                {"items": ["Alice", "alice", "Bob", "Alice "]}
            )
        )

        self.assertEqual(result["total_count"], 4)
        self.assertEqual(result["unique_count"], 2)
        self.assertEqual(result["duplicate_count"], 2)
        self.assertEqual(result["count"], 2)

    def test_count_items_can_return_non_unique_count_and_handles_dicts(self):
        result = json.loads(
            count_items.invoke(
                {
                    "items": [{"name": "Alice"}, {"name": "Alice"}, {"name": "Bob"}],
                    "unique": False,
                }
            )
        )

        self.assertEqual(result["total_count"], 3)
        self.assertEqual(result["unique_count"], 2)
        self.assertEqual(result["count"], 3)

    def test_compare_lists_reports_missing_and_extra_items(self):
        result = json.loads(
            compare_lists.invoke(
                {
                    "first_list": ["Germana Kroll", "James Berg", "Elin Echeverria"],
                    "second_list": ["germana kroll", "Elin Echeverria", "Extra Person"],
                }
            )
        )

        self.assertEqual(result["first_unique_count"], 3)
        self.assertEqual(result["second_unique_count"], 3)
        self.assertEqual(result["in_both_count"], 2)
        self.assertEqual(result["only_in_first"], ["James Berg"])
        self.assertEqual(result["only_in_second"], ["Extra Person"])
        self.assertFalse(result["exact_match"])

    def test_group_and_count_groups_records_with_optional_labels(self):
        records = [
            {"name": "Alice", "job_title": "Accountant"},
            {"name": "Bob", "job_title": "Attorney"},
            {"name": "Carol", "job_title": "Accountant"},
            {"name": "Dave", "job_title": None},
        ]

        result = json.loads(
            group_and_count.invoke(
                {
                    "records": records,
                    "group_by": "job_title",
                    "label_field": "name",
                }
            )
        )

        self.assertEqual(result["total_records"], 4)
        self.assertEqual(result["group_count"], 3)
        self.assertEqual(
            result["groups"],
            [
                {"group": "Accountant", "count": 2, "items": ["Alice", "Carol"]},
                {"group": "(missing)", "count": 1, "items": ["Dave"]},
                {"group": "Attorney", "count": 1, "items": ["Bob"]},
            ],
        )

    def test_extract_field_supports_nested_paths_and_dedupes(self):
        records = [
            {"properties": {"name": "Alice"}},
            {"properties": {"name": "Bob"}},
            {"properties": {"name": "alice"}},
            {"properties": {}},
        ]

        result = json.loads(
            extract_field.invoke(
                {"records": records, "field": "properties.name", "sort_items": True}
            )
        )

        self.assertEqual(result["count"], 2)
        self.assertEqual(result["missing_count"], 1)
        self.assertEqual(result["values"], ["Alice", "Bob"])

    def test_resolve_date_range_handles_quarters_months_and_weeks(self):
        q1 = json.loads(resolve_date_range.invoke({"period": "Q1 2024"}))
        feb = json.loads(resolve_date_range.invoke({"period": "February 2024"}))
        week = json.loads(resolve_date_range.invoke({"period": "week starting on 2024-02-05"}))

        self.assertEqual((q1["start_date"], q1["end_date"]), ("2024-01-01", "2024-03-31"))
        self.assertEqual((feb["start_date"], feb["end_date"]), ("2024-02-01", "2024-02-29"))
        self.assertEqual((week["start_date"], week["end_date"]), ("2024-02-05", "2024-02-11"))

    def test_filter_by_date_range_filters_inclusively(self):
        records = [
            {"file_name": "a.eml", "date": "2024-01-31"},
            {"file_name": "b.eml", "date": "2024-02-15T10:30:00"},
            {"file_name": "c.eml", "date": "2024-03-01"},
        ]

        result = json.loads(
            filter_by_date_range.invoke(
                {
                    "records": records,
                    "date_field": "date",
                    "start_date": "2024-02-01",
                    "end_date": "2024-02-29",
                }
            )
        )

        self.assertEqual(result["matched_count"], 1)
        self.assertEqual(result["records"][0]["file_name"], "b.eml")

    def test_calculate_evaluates_safe_math_and_rejects_unsafe_input(self):
        ok = json.loads(calculate.invoke({"expression": "round((122 - 100) / 122 * 100, 2)"}))
        bad = json.loads(calculate.invoke({"expression": "__import__('os').system('echo hi')"}))
        div_zero = json.loads(calculate.invoke({"expression": "10 / 0"}))
        big_exp = json.loads(calculate.invoke({"expression": "2 ** 5000"}))
        unary_and_funcs = json.loads(calculate.invoke({"expression": "max(-5, abs(-3), sum([1, 2]))"}))

        self.assertEqual(ok["result"], 18.03)
        self.assertIn("error", bad)
        self.assertIn("error", div_zero)
        self.assertIn("error", big_exp)
        self.assertEqual(unary_and_funcs["result"], 3)
        self.assertEqual(len(DEFAULT_TOOLS), 7)

    def test_resolve_date_range_additional_formats_and_errors(self):
        iso_q = json.loads(resolve_date_range.invoke({"period": "2024-Q2"}))
        num_m = json.loads(resolve_date_range.invoke({"period": "month 2 of 2024"}))
        year = json.loads(resolve_date_range.invoke({"period": "2024"}))
        week_of = json.loads(resolve_date_range.invoke({"period": "week of 2024-02-07"}))
        bad = json.loads(resolve_date_range.invoke({"period": "sometime later"}))

        self.assertEqual((iso_q["start_date"], iso_q["end_date"]), ("2024-04-01", "2024-06-30"))
        self.assertEqual((num_m["start_date"], num_m["end_date"]), ("2024-02-01", "2024-02-29"))
        self.assertEqual((year["start_date"], year["end_date"]), ("2024-01-01", "2024-12-31"))
        self.assertEqual((week_of["start_date"], week_of["end_date"]), ("2024-02-05", "2024-02-11"))
        self.assertIn("error", bad)

    def test_filter_by_date_range_nested_field_and_invalid_bounds(self):
        records = [
            {"properties": {"date": "2024-02-10"}},
            {"properties": {"date": "not-a-date"}},
            {"properties": {}},
        ]
        ok = json.loads(
            filter_by_date_range.invoke(
                {
                    "records": records,
                    "date_field": "properties.date",
                    "start_date": "2024-02-01",
                    "end_date": "2024-02-28",
                }
            )
        )
        bad_start = json.loads(
            filter_by_date_range.invoke({"records": records, "start_date": "invalid"})
        )
        self.assertEqual(ok["matched_count"], 1)
        self.assertEqual(ok["unparsed_count"], 2)
        self.assertIn("error", bad_start)

    def test_list_tools_case_sensitive_and_non_unique_modes(self):
        counts = json.loads(
            count_items.invoke({"items": ["A", "a"], "unique": True, "case_sensitive": True})
        )
        self.assertEqual(counts["count"], 2)

        grouped = json.loads(
            group_and_count.invoke(
                {"records": [{"dept": "Eng"}, {"dept": "Eng"}], "group_by": "dept"}
            )
        )
        self.assertEqual(grouped["groups"], [{"group": "Eng", "count": 2}])

        extracted = json.loads(
            extract_field.invoke(
                {
                    "records": [{"name": "Alice"}, {"name": "alice"}],
                    "field": "name",
                    "unique": False,
                }
            )
        )
        self.assertEqual(extracted["values"], ["Alice", "alice"])


if __name__ == "__main__":
    unittest.main()
