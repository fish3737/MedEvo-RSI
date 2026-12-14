"""Recompute matched MedAgentBench scores from the numeric trial log. Python 3.9+."""
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

RESULTS = Path(__file__).resolve().parents[1] / "results"
METRICS = ("solved", "process")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def load_trials(path, k):
    """One baseline and either one stored or K generated runs per task."""
    trials = defaultdict(dict)
    meta, workflows = {}, {}
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            task, wf, split = row["task"], row["workflow"], row["split"]
            require(split in {"seen", "unseen"}, f"{task}: unknown split")
            require(meta.setdefault(task, (wf, split)) == (wf, split), f"{task}: inconsistent metadata")
            slot = row["route"], int(row["trial"])
            require(slot not in trials[task], f"{task}: duplicate {slot}")
            solved, process = int(row["solved"]), float(row["process"])
            require((solved == 1 and process == 1) or (solved == 0 and 0 <= process <= 0.5),
                    f"{task}: invalid scores")
            trials[task][slot] = (solved, process)
    tasks = []
    for task, runs in trials.items():
        wf, split = meta[task]
        require(("alone", 0) in runs, f"{task}: missing baseline")
        alone = runs.pop(("alone", 0))
        route = "stored" if ("stored", 0) in runs else "generated"
        expected = 1 if route == "stored" else k
        require(set(runs) == {(route, i) for i in range(expected)}, f"{task}: incomplete or mixed routes")
        require(workflows.setdefault(wf, (split, route)) == (split, route), f"{wf}: mixed tasks")
        # Weight tasks equally, regardless of how many candidates each one has.
        guided = tuple(mean(col) for col in zip(*runs.values()))
        tasks.append((wf, split, route, alone, guided))
    return tasks


def compare(tasks):
    return [(100 * mean(t[3][i] for t in tasks), 100 * mean(t[4][i] for t in tasks))
            for i in range(len(METRICS))]


def main():
    ref = json.loads((RESULTS / "scores.json").read_text(encoding="utf-8"))
    counts = ref["counts"]
    k = counts["K"]
    tasks = load_trials(RESULTS / "trials.csv", k)
    stored = [t for t in tasks if t[2] == "stored"]
    generated = [t for t in tasks if t[2] == "generated"]
    require(len(tasks) == counts["test tasks"] and len(stored) == counts["tasks with a stored harness"]
            and len(generated) == counts["tasks with written candidates"], "Task counts disagree")
    require(k * len(generated) == counts["candidates expected"] == counts["candidates followed"]
            and counts["lost attempts"] == 0, "Expected a complete candidate log")

    print("Split                 Tasks    Outcome (%) + pp        Process (%) + pp")
    for name, group in [
        ("all", tasks), ("seen", [t for t in tasks if t[1] == "seen"]),
        ("unseen", [t for t in tasks if t[1] == "unseen"]), ("stored", stored),
        ("generated", generated), ("generated / seen", [t for t in generated if t[1] == "seen"]),
    ]:
        stats = compare(group)
        if name in ("all", "seen", "unseen"):
            for i, method in enumerate(("solver_only", "with_harness")):
                expected = ref[method][name]
                require(len(group) == expected["tasks"], f"{name}: task count mismatch")
                for metric, pair in zip(METRICS, stats):
                    require(math.isclose(pair[i], expected[metric], abs_tol=1e-9, rel_tol=0),
                            f"{method}/{name}/{metric}: mismatch")
        values = [f"{a:5.2f} -> {b:5.2f} ({b-a:+6.2f})" for a, b in stats]
        print(f"{name:21} {len(group):4}   " + "   ".join(values))

    changes = Counter((t[3][0], t[4][0]) for t in stored)
    print(f"Stored skills: {changes[0,1]} rescued, {changes[1,0]} regressed, "
          f"{changes[1,1]} solved both, {changes[0,0]} failed both.")
    print(f"{len(set(t[0] for t in generated))} workflows x {k} candidates, "
          f"{len(generated) * k} candidate-task runs. All means and counts match scores.json.")


if __name__ == "__main__":
    main()
