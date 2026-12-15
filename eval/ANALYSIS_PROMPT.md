# Requesting an evaluation analysis

After running the evaluation, tell the assistant which run to inspect (for example, `eval/eval_2`) and paste this request:

> Analyze the Librarian evaluation in `eval/eval_N` (replace this with the run directory). Read its `results.jsonl`, `stats.json`, `summary.md`, prompt snapshot, and Git metadata. If earlier run directories are available, compare this run with them. Report:
>
> 1. Overall results: exact-match rate, list-answer precision/recall/F1, abstentions, parse failures, latency, token usage, model calls, and tool usage. Explain what each metric does and does not establish.
> 2. Results by question category and answer type. Identify strongest and weakest areas.
> 3. A short, evidence-based review of representative successes and failures, referencing question IDs. For failures, separate likely causes: missing/incomplete source data, retrieval/query/tool failure, reasoning or prompt behavior, output-format/parsing, or ambiguous ground truth. Mark uncertain attribution as uncertain; do not assume every miss is an agent error.
> 4. Cost/latency and tool-call patterns, including avoidable searches or other signs of inefficient behavior.
> 5. A prioritized, concrete list of recommended next changes, with the evidence each change addresses. Distinguish prompt, tool/retrieval, data, and evaluation-harness changes. Do not modify code unless I explicitly ask.
>
> Be candid about limitations: the runner's scores are automatic comparisons against the supplied answers, not human-verified judgments. List scoring is order-insensitive and compares normalized sets, so call out duplicate/order issues or cases where the reference answer may itself be incomplete. Do not claim a causal improvement from run-to-run differences unless the runs are comparable and their prompt/code snapshots support that conclusion.

## Run artifacts

Each run folder contains machine-readable per-question records (`results.jsonl`), a readable answer log (`answers.txt`), aggregate metrics (`stats.json`, `summary.md`), Git metadata (`git_info.txt`), and a snapshot of the prompts used (`prompts/` and `system.prompt`). Share the run folder name and, when comparing versions, the earlier run folder names too.
