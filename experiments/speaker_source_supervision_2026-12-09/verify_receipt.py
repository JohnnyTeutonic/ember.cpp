"""Recompute the public Ember speaker-name result from its paired receipt."""

import json
from pathlib import Path
from statistics import mean


def counts(rows, arm):
    by_role, by_history = {}, {}
    for row in rows:
        correct = row[arm]["correct"]
        by_role[row["role"]] = by_role.get(row["role"], 0) + correct
        by_history.setdefault(row["pair"], []).append(correct)
    assert all(len(flags) == 2 for flags in by_history.values())
    return {
        "correct": sum(by_role.values()),
        "by_role": by_role,
        "both_correct": sum(all(flags) for flags in by_history.values()),
        "gold_rank_one": sum(row[arm]["gold_rank_one"] for row in rows),
        "gold_mass": mean(row[arm]["gold_mass"] for row in rows),
    }


def main():
    path = Path(__file__).with_name("receipt.json")
    data = json.loads(path.read_text(encoding="utf-8"))
    rows = data["fresh_rows"]
    scenes = {}
    for row in rows:
        scenes.setdefault(row["scene"], []).append(row)
    assert len(rows) == 72 and len(scenes) == 18
    expected = {(assignment, role) for assignment in (0, 1) for role in ("user", "assistant")}
    assert all(len(group) == 4 and {(r["assignment"], r["role"]) for r in group} == expected
               for group in scenes.values())
    parent, candidate = (counts(rows, arm) for arm in ("parent", "candidate"))
    assert {"parent": parent, "candidate": candidate} == data["fresh_summary"]
    guard = data["context"]["guard_nll"]
    gate = {
        "at_least_45_of_72": candidate["correct"] >= 45,
        "improves_by_at_least_8": candidate["correct"] - parent["correct"] >= 8,
        "at_least_22_each_role": all(n >= 22 for n in candidate["by_role"].values()),
        "at_least_18_paired": candidate["both_correct"] >= 18,
        "chat_guard": guard["candidate"] - guard["parent"] <= 0.10,
    }
    assert gate == data["release_checks"]
    assert all(gate.values()) == data["release_passed"]
    print(json.dumps({"fresh": data["fresh_summary"], "release_checks": gate}, indent=2))


if __name__ == "__main__":
    main()
