# Eval 1 Summary

- **Commit:** `edb53870c7b4092e87b7da7bcd0b5676451e46f9` (`main`)
- **Questions:** 100
- **Total / Avg Elapsed:** 1358.86s / 13.59s
- **Avg Input / Output Tokens:** 92377.3 / 1427.8
- **Avg Model Calls:** 5.75 (max 19)
- **Tool Calls:** {'cypher_query': 447, 'vector_search': 29, 'fulltext_search': 210, 'resolve_date_range': 26, 'count_items': 3}
- **Questions with >=10 search calls:** 21

## Outcome Breakdown

- Exact / Correct: ~48 / 100
- Close / Partial: ~23 / 100
- Wrong due to unfinished Knowledge Base: ~23 / 100
- Wrong due to agent / prompt behavior: ~6 / 100

## By Category

| Category | Count | Avg Elapsed (s) | Avg Input Tokens | Avg Output Tokens |
|---|---:|---:|---:|---:|
| hire_dates | 24 | 22.91 | 216545.8 | 2213.6 |
| meeting_occurrences | 14 | 6.42 | 30632.4 | 715.8 |
| meeting_organizer | 8 | 4.95 | 21256.9 | 596.9 |
| meeting_participants | 8 | 4.26 | 16344.8 | 509.0 |
| project_meetings | 8 | 8.07 | 38161.4 | 757.6 |
| cadence_meetings | 8 | 15.93 | 68269.1 | 1743.8 |
| boolean_meeting_type | 7 | 16.43 | 92191.9 | 1760.0 |
| topic_meetings | 7 | 11.19 | 39932.4 | 1300.3 |
| meeting_absences | 7 | 28.51 | 197566.7 | 3054.4 |
| employee_roster | 5 | 9.98 | 21053.0 | 1387.6 |
| corpus_counts | 4 | 2.67 | 11605.0 | 259.2 |
