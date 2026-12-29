"""Prepare and score human-reviewed Codex prompt evaluations offline."""

import argparse
import json
from pathlib import Path


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def new_review(suite, args):
    return {
        "suite_version": suite["version"],
        "prompt_id": args.prompt_id,
        "model": args.model,
        "context": args.context,
        "trial": args.trial,
        "cases": {
            case["id"]: {
                "evidence": "",
                "scores": {criterion["id"]: None for criterion in case["criteria"]},
            }
            for case in suite["cases"]
        },
    }


def score(suite, review):
    if review["suite_version"] != suite["version"]:
        raise ValueError("Review uses a different suite version.")
    records = review["cases"]
    if set(records) != {case["id"] for case in suite["cases"]}:
        raise ValueError("Review case IDs do not match the suite.")
    if any(not review[key].strip() for key in ("prompt_id", "model", "context", "trial")):
        raise ValueError("Review metadata must be filled in.")

    results = {}
    for case in suite["cases"]:
        case_id = case["id"]
        record = records[case_id]
        scores = record["scores"]
        criteria = case["criteria"]
        if set(scores) != {criterion["id"] for criterion in criteria}:
            raise ValueError(f"{case_id}: criterion IDs do not match the suite.")
        if any(type(value) is not int or value not in (0, 1) for value in scores.values()):
            raise ValueError(f"{case_id}: every score must be the integer 0 or 1.")
        if not record["evidence"].strip():
            raise ValueError(f"{case_id}: add evidence from the response or trace.")
        failed = [
            criterion["id"]
            for criterion in criteria
            if criterion["critical"] and scores[criterion["id"]] == 0
        ]
        points = sum(scores.values())
        results[case_id] = {
            "earned": points,
            "possible": len(criteria),
            "critical_failed": failed,
            "area": case["area"],
            "pass": not failed and points >= len(criteria) - 1,
        }
    return results


def summary(review, results):
    earned = sum(row["earned"] for row in results.values())
    possible = sum(row["possible"] for row in results.values())
    return {
        "prompt_id": review["prompt_id"],
        "trial": review["trial"],
        "earned": earned,
        "possible": possible,
        "percent": round(100 * earned / possible, 2),
        "cases_passed": sum(row["pass"] for row in results.values()),
        "critical_failures": {
            case_id: row["critical_failed"]
            for case_id, row in results.items()
            if row["critical_failed"]
        },
        "cases": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list", help="List cases.")
    show = commands.add_parser("show", help="Print the case prompt only.")
    show.add_argument("case_id")
    init = commands.add_parser("init", help="Make a blank review file.")
    init.add_argument("output", type=Path)
    for name in ("prompt-id", "model", "context", "trial"):
        init.add_argument(f"--{name}", required=True)
    report = commands.add_parser("score", help="Score a completed review or compare two.")
    report.add_argument("review", type=Path)
    report.add_argument("--against", type=Path, help="Baseline review file.")
    args = parser.parse_args()
    suite = read_json(Path(__file__).with_name("cases.json"))

    try:
        if args.command == "list":
            for case in suite["cases"]:
                print(case["id"], case["area"])
            return
        if args.command == "show":
            for case in suite["cases"]:
                if case["id"] == args.case_id:
                    print(case["prompt"])
                    return
            raise ValueError(f"Unknown case ID: {args.case_id}")
        if args.command == "init":
            with args.output.open("x", encoding="utf-8") as file:
                json.dump(new_review(suite, args), file, ensure_ascii=False, indent=2)
                file.write("\n")
            return

        review = read_json(args.review)
        result = summary(review, score(suite, review))
        if args.against:
            baseline = read_json(args.against)
            if any(review[key] != baseline[key] for key in ("model", "context", "trial")):
                raise ValueError("Use the same model, context, and trial for both reviews.")
            if review["prompt_id"] == baseline["prompt_id"]:
                raise ValueError("A/B comparison requires two different prompt IDs.")
            base_result = summary(baseline, score(suite, baseline))
            result = {
                "baseline": base_result,
                "candidate": result,
                "delta_percentage_points": round(result["percent"] - base_result["percent"], 2),
                "delta_by_case": {
                    case_id: result["cases"][case_id]["earned"] - row["earned"]
                    for case_id, row in base_result["cases"].items()
                },
            }
        print(json.dumps(result, ensure_ascii=False, indent=2))
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
