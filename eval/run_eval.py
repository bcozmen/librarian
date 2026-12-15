from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

DEFAULT_QUESTIONS_PATH = Path(
    "/home/baris/basidex/dataset/corporatebench/data/kb_qa/streamvibe_questions.json"
)
LIBRARIAN_ROOT = Path(__file__).resolve().parents[1]
PROMPTS_DIR = LIBRARIAN_ROOT / "src" / "librarian" / "queries" / "prompt"
EVAL_ROOT = Path(__file__).resolve().parent

_TYPE_INSTRUCTIONS = {
    "int": 'an integer (e.g. 7), or null if the value cannot be determined from the data',
    "bool": 'a JSON boolean (true or false), or null if it cannot be determined',
    "str": 'a single string (just the requested name/title/value), or null if unknown',
    "List[str]": (
        'a JSON array containing every matching item (use [] if none); each item must be '
        'only the canonical requested value (such as a person name or meeting title), '
        'with no filename, date, citation, type label, or explanation'
    ),
}


def next_eval_dir(eval_root: Path = EVAL_ROOT, name: str | None = None) -> Path:
    if name:
        target = eval_root / name
        target.mkdir(parents=True, exist_ok=False)
        return target

    existing = []
    for path in eval_root.iterdir():
        if path.is_dir():
            match = re.fullmatch(r"eval_(\d+)", path.name)
            if match:
                existing.append(int(match.group(1)))
    next_index = (max(existing) + 1) if existing else 1
    target = eval_root / f"eval_{next_index}"
    target.mkdir(parents=True, exist_ok=False)
    return target


def snapshot_run_metadata(run_dir: Path, repo_root: Path = LIBRARIAN_ROOT) -> None:
    prompts_out = run_dir / "prompts"
    if PROMPTS_DIR.exists():
        shutil.copytree(PROMPTS_DIR, prompts_out, dirs_exist_ok=True)
        system_prompt = PROMPTS_DIR / "system.prompt"
        if system_prompt.exists():
            shutil.copy2(system_prompt, run_dir / "system.prompt")

    def _git(*args: str) -> str:
        try:
            proc = subprocess.run(
                ["git", "-C", str(repo_root), *args],
                capture_output=True,
                text=True,
                check=True,
            )
            return proc.stdout.strip()
        except Exception:
            return "unavailable"

    lines = [
        f"commit: {_git('rev-parse', 'HEAD')}",
        f"short: {_git('rev-parse', '--short', 'HEAD')}",
        f"branch: {_git('branch', '--show-current')}",
        f"date: {_git('log', '-1', '--format=%ci')}",
        f"subject: {_git('log', '-1', '--format=%s')}",
        f"dirty: {'yes' if _git('status', '--short') else 'no'}",
    ]
    (run_dir / "git_info.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_eval_query(question: dict[str, Any], *, structured: bool = True) -> str:
    text = question["question"]
    if not structured:
        return text

    answer_type = question.get("answer_type", "str")
    type_hint = _TYPE_INSTRUCTIONS.get(answer_type, "the requested value")
    return (
        f"{text}\n\n"
        f"[Output format]\n"
        f"Expected answer_type: {answer_type}.\n"
        f"Return exactly one JSON object and nothing else (no prose, Markdown, or code fence), "
        f"with exactly these keys:\n"
        f'- "answer": {type_hint}\n'
        f'- "notes": concise evidence summary or limitation (one short paragraph); put all '
        f"citations, filenames, and dates here, never inside answer values"
    )


def parse_structured_answer(raw_answer: str, answer_type: str) -> tuple[Any, str, bool]:
    """Extract (parsed_answer, notes, parse_ok) from an agent response."""
    text = (raw_answer or "").strip()
    candidates = re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.S)
    if not candidates and text.startswith("{") and text.endswith("}"):
        candidates = [text]
    if not candidates:
        last_brace = text.rfind("{")
        if last_brace != -1:
            candidates = [text[last_brace:]]

    for raw_json in reversed(candidates):
        try:
            payload = json.loads(raw_json)
        except json.JSONDecodeError:
            continue
        if isinstance(payload, dict) and "answer" in payload:
            value = _coerce_answer(payload["answer"], answer_type)
            notes = str(payload.get("notes") or "")
            return value, notes, True

    return None, text, False


def _coerce_answer(value: Any, answer_type: str) -> Any:
    if value is None:
        return None
    if answer_type == "int":
        if isinstance(value, bool):
            return None
        if isinstance(value, int):
            return value
        if isinstance(value, str) and re.fullmatch(r"-?\d+", value.strip()):
            return int(value.strip())
        return None
    if answer_type == "bool":
        if isinstance(value, bool):
            return value
        if isinstance(value, str):
            lowered = value.strip().casefold()
            if lowered in {"true", "yes"}:
                return True
            if lowered in {"false", "no"}:
                return False
        return None
    if answer_type == "List[str]":
        if isinstance(value, list):
            return [str(item).strip() for item in value if item is not None and str(item).strip()]
        return None
    if answer_type == "str":
        return str(value).strip()
    return value


def score_prediction(predicted: Any, truth: Any, answer_type: str) -> dict[str, Any]:
    if predicted is None:
        return {"exact_match": False, "abstained": True, "precision": 0.0, "recall": 0.0, "f1": 0.0}

    if answer_type in {"int", "bool"}:
        exact = predicted == truth and type(predicted) is type(truth)
        score = 1.0 if exact else 0.0
        return {"exact_match": exact, "abstained": False, "precision": score, "recall": score, "f1": score}

    if answer_type == "str":
        exact = str(predicted).strip().casefold() == str(truth).strip().casefold()
        score = 1.0 if exact else 0.0
        return {"exact_match": exact, "abstained": False, "precision": score, "recall": score, "f1": score}

    if answer_type == "List[str]":
        pred_set = {str(x).strip().casefold() for x in predicted if str(x).strip()}
        true_set = {str(x).strip().casefold() for x in truth if str(x).strip()}
        if not pred_set and not true_set:
            return {"exact_match": True, "abstained": False, "precision": 1.0, "recall": 1.0, "f1": 1.0}
        if not pred_set or not true_set:
            return {"exact_match": False, "abstained": False, "precision": 0.0, "recall": 0.0, "f1": 0.0}
        tp = len(pred_set & true_set)
        precision = tp / len(pred_set)
        recall = tp / len(true_set)
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
        return {
            "exact_match": pred_set == true_set,
            "abstained": False,
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
        }

    exact = predicted == truth
    score = 1.0 if exact else 0.0
    return {"exact_match": exact, "abstained": False, "precision": score, "recall": score, "f1": score}


def categorize_question(question_text: str) -> str:
    ql = question_text.lower()
    if (
        "total number of departments" in ql
        or "how many tasks" in ql
        or "total number of teams" in ql
        or "how many employees are mentioned" in ql
    ):
        return "corpus_counts"
    if "who are the employees" in ql or "which employees work" in ql or "who works for" in ql:
        return "employee_roster"
    if "started working" in ql or "began working" in ql or "began employment" in ql or "joined streamvibe" in ql:
        return "hire_dates"
    if "organizer of" in ql or "who set up" in ql or "who organized" in ql:
        return "meeting_organizer"
    if "participated in" in ql or "were present" in ql or "attended the" in ql:
        return "meeting_participants"
    if "missed some meetings" in ql or "didn't attend all" in ql or "was absent" in ql:
        return "meeting_absences"
    if "associated with" in ql or "linked to" in ql or "attached to" in ql:
        return "project_meetings"
    if "biweekly meetings" in ql or "weekly meetings" in ql or "monthly meetings" in ql:
        return "cadence_meetings"
    if "how many occurrences" in ql or "how many times" in ql or "total number of times" in ql:
        return "meeting_occurrences"
    if ql.startswith("did ") or ql.startswith("were there "):
        return "boolean_meeting_type"
    if "titles of the meetings about" in ql or "meetings discussed" in ql:
        return "topic_meetings"
    return "other"


def summarize_results(records: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(records)
    if n == 0:
        return {"total_questions": 0}

    tool_counts: Counter[str] = Counter()
    by_cat: defaultdict[str, list[dict[str, Any]]] = defaultdict(list)

    for rec in records:
        for call in rec.get("tool_calls", []):
            name = call.get("tool_name")
            if name:
                tool_counts[name] += 1
        by_cat[rec["category"]].append(rec)

    def _avg(values: list[float | int | None]) -> float | None:
        nums = [v for v in values if isinstance(v, (int, float))]
        return round(sum(nums) / len(nums), 2) if nums else None

    def _model_call_count(stats: dict[str, Any]) -> int | float | None:
        calls = stats.get("model_calls")
        if isinstance(calls, (list, tuple)):
            return len(calls)
        if isinstance(calls, (int, float)):
            return calls
        return None

    exact_matches = sum(1 for r in records if r["score"]["exact_match"])
    abstained = sum(1 for r in records if r["score"]["abstained"])
    parsed_ok = sum(1 for r in records if r["parse_ok"])

    return {
        "total_questions": n,
        "exact_match_count": exact_matches,
        "exact_match_rate": round(exact_matches / n, 4),
        "avg_f1": round(sum(r["score"]["f1"] for r in records) / n, 4),
        "abstained_count": abstained,
        "parse_ok_count": parsed_ok,
        "total_elapsed_seconds": round(sum(r["stats"].get("elapsed_seconds") or 0 for r in records), 2),
        "avg_elapsed_seconds": _avg([r["stats"].get("elapsed_seconds") for r in records]),
        "avg_input_tokens": _avg([r["stats"].get("input_tokens") for r in records]),
        "avg_output_tokens": _avg([r["stats"].get("output_tokens") for r in records]),
        "avg_model_calls": _avg([_model_call_count(r["stats"]) for r in records]),
        "tool_call_counts": dict(tool_counts),
        "categories": {
            cat: {
                "count": len(items),
                "exact_match_count": sum(1 for r in items if r["score"]["exact_match"]),
                "avg_f1": round(sum(r["score"]["f1"] for r in items) / len(items), 4),
                "abstained_count": sum(1 for r in items if r["score"]["abstained"]),
                "avg_elapsed_seconds": _avg([r["stats"].get("elapsed_seconds") for r in items]),
                "avg_input_tokens": _avg([r["stats"].get("input_tokens") for r in items]),
            }
            for cat, items in sorted(by_cat.items(), key=lambda kv: -len(kv[1]))
        },
    }


def format_summary_markdown(run_name: str, stats: dict[str, Any]) -> str:
    lines = [
        f"# {run_name} Summary",
        "",
        f"- **Questions:** {stats['total_questions']}",
        f"- **Exact Match:** {stats['exact_match_count']} / {stats['total_questions']} ({stats['exact_match_rate'] * 100:.1f}%)",
        f"- **Avg F1:** {stats['avg_f1']}",
        f"- **Abstained (null):** {stats['abstained_count']}",
        f"- **Structured Parse OK:** {stats['parse_ok_count']} / {stats['total_questions']}",
        f"- **Total / Avg Elapsed:** {stats['total_elapsed_seconds']}s / {stats['avg_elapsed_seconds']}s",
        f"- **Avg Input / Output Tokens:** {stats['avg_input_tokens']} / {stats['avg_output_tokens']}",
        f"- **Avg Model Calls:** {stats['avg_model_calls']}",
        f"- **Tool Calls:** {stats['tool_call_counts']}",
        "",
        "## By Category",
        "",
        "| Category | Count | Exact | Avg F1 | Abstained | Avg Elapsed (s) | Avg Input Tokens |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for cat, info in stats.get("categories", {}).items():
        lines.append(
            f"| {cat} | {info['count']} | {info['exact_match_count']} | {info['avg_f1']:.3f} | "
            f"{info['abstained_count']} | {info['avg_elapsed_seconds']} | {info['avg_input_tokens']} |"
        )
    return "\n".join(lines) + "\n"


def run_evaluation(
    *,
    questions_path: Path = DEFAULT_QUESTIONS_PATH,
    eval_root: Path = EVAL_ROOT,
    name: str | None = None,
    offset: int = 0,
    limit: int = 100,
    structured: bool = True,
    show_steps: bool = False,
) -> Path:
    from tqdm import tqdm

    source_dir = str(LIBRARIAN_ROOT / "src")
    if source_dir not in sys.path:
        sys.path.insert(0, source_dir)

    from librarian import Librarian

    run_dir = next_eval_dir(eval_root, name=name)
    snapshot_run_metadata(run_dir)

    with questions_path.open("r", encoding="utf-8") as file:
        questions = json.load(file)["questions"][offset : offset + limit]

    librarian = Librarian()
    records: list[dict[str, Any]] = []

    results_path = run_dir / "results.jsonl"
    answers_path = run_dir / "answers.txt"

    for question in tqdm(questions):
        prompt_text = build_eval_query(question, structured=structured)
        raw_answer, tool_calls = librarian.ask(
            prompt_text,
            output=True,
            show_steps=show_steps,
            return_tool_calls=True,
        )
        answer_type = question.get("answer_type", "str")
        if structured:
            parsed_answer, notes, parse_ok = parse_structured_answer(raw_answer, answer_type)
        else:
            parsed_answer, notes, parse_ok = raw_answer, "", True

        score = score_prediction(parsed_answer, question["answer"], answer_type)
        stats = dict(librarian.last_run_stats or {})
        record = {
            "id": question.get("id"),
            "category": categorize_question(question["question"]),
            "question": question["question"],
            "answer_type": answer_type,
            "true_answer": question["answer"],
            "parsed_answer": parsed_answer,
            "notes": notes,
            "parse_ok": parse_ok,
            "score": score,
            "raw_answer": raw_answer,
            "tool_calls": tool_calls,
            "stats": stats,
        }
        records.append(record)

        with results_path.open("a", encoding="utf-8") as rf:
            rf.write(json.dumps(record, ensure_ascii=False) + "\n")

        with answers_path.open("a", encoding="utf-8") as af:
            af.write(f"Question: {question['question']}\n")
            af.write(f"Answer Type: {answer_type}\n")
            af.write(f"Parsed Answer: {json.dumps(parsed_answer, ensure_ascii=False)}\n")
            af.write(f"Score: {json.dumps(score, ensure_ascii=False)}\n")
            af.write(f"Answer: {raw_answer}\n")
            af.write(f"Tool calls: {json.dumps(tool_calls, ensure_ascii=False)}\n")
            af.write(f"True Answer: {question['answer']}\n")
            af.write(librarian._get_run_stats())
            af.write("-" * 50 + "\n")

    summary = summarize_results(records)
    (run_dir / "stats.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (run_dir / "summary.md").write_text(
        format_summary_markdown(run_dir.name, summary), encoding="utf-8"
    )
    print(f"\nSaved evaluation to {run_dir}")
    print(format_summary_markdown(run_dir.name, summary))
    return run_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Librarian RAG evaluation and save snapshots.")
    parser.add_argument("--questions-path", type=Path, default=DEFAULT_QUESTIONS_PATH)
    parser.add_argument("--eval-dir", type=Path, default=EVAL_ROOT)
    parser.add_argument("--name", type=str, default=None, help="Optional folder name (default: eval_<N>)")
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--no-structured", action="store_true", help="Do not append JSON output instructions")
    parser.add_argument("--show-steps", action="store_true")
    args = parser.parse_args()

    run_evaluation(
        questions_path=args.questions_path,
        eval_root=args.eval_dir,
        name=args.name,
        offset=args.offset,
        limit=args.limit,
        structured=not args.no_structured,
        show_steps=args.show_steps,
    )


if __name__ == "__main__":
    main()
