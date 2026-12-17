"""Whole-file coverage and mutation from the whole-file pass's logs (fyp-paper#7, section 5).

usable_score.py reads only the target function's lines (FunctionMutationLOG), also in a
log written with MUTATION_SCOPE=file, so its report of a whole-file run is the target
function's score measured again, not the whole-file outcome. This script reads the
whole-file lines of the same logs, `CoverageLOG` and `MutationLOG`, each anchored to the
start of its line so `FunctionCoverageLOG` and `FunctionMutationLOG` never match.

It reuses usable_score.py for everything else, unchanged: which log is read per instance,
each sample's outcome (whether the filtered suite passed, or scores 0), the per-instance
target mutant count that decides eligibility (rule 3), rule 4 from the skipped files, and
the run-identity check (--identity, --source).

Each sample gets two whole-file values, coverage and mutation, each "score" (measured),
"zero" or "unknown":

  zero      the sample scores 0 under usable_score.py (no test passed alone, the filtered
            suite failed, the test command timed out, or the suite passed without
            executing the code file: deviation log, item 6). Both coverage and mutation
            are 0.
  coverage  the suite passed: `CoverageLOG` is the measurement; any other CoverageFAIL, or
            no coverage line, is unknown. Coverage is measured before mutation starts, so a
            sample whose mutation is unknown can still have known coverage.
  mutation  the suite passed and mutation started: `MutationLOG` is the measurement only if
            the run neither timed out (`MutationTimeout`) nor failed (`MutationFAIL`). The
            harness writes `MutationLOG` after a timeout too, from the mutants that finished
            (cr-rate's estimate), so a number alone is not a finished measurement: it is
            unknown (mutation incomplete). Not started, or no `MutationLOG`: unknown.
  unknown   the suite never passed and usable_score.py calls the sample unknown (a harness
            error, or the log was cut off): unknown for both values. A passing sample whose
            function score alone is unknown (FunctionMutationFAIL) keeps its whole-file
            values, which come from lines that step does not write.

Fixed before any whole-file coverage or mutation value was seen (written 17 Dec 2026):

  Population: the whole-file sample (--sample-ids, file_sample_ids.txt), instances in
    both arms and not excluded under rule 4, eligible as for the primary outcome (the
    target function has at least one mutant). The sample was drawn from the confirmatory
    population, so --dev-ids, when given, must not overlap it. With proportional
    allocation it estimates the population without reweighting (fyp-paper#7 section 8),
    so means are unweighted.
  Usable (per value): an instance's arm score is the mean over its k samples, 0 included.
    Primary, as for the primary outcome: an instance with any unknown sample in either arm
    is left out. Sensitivity: unknown samples scored 0.
  Both-pass (per value): an arm's score is the mean over its measured samples ("score":
    the suite passed and the value was measured); an instance counts only if both arms
    have at least one. Samples scored 0 are not in it.
  Statistics: per instance d = kg_only minus instruct, its mean with a 95% bootstrap
    interval over instances (usable_score.boot_ci: 10,000 resamples, seed 0). Secondary
    and descriptive: no test, no Holm adjustment.
  Completion: per arm, and per arm and repository, the samples whose whole-file mutation
    started and how many finished (section 2: reported per arm and repository).

Usage, from the logs (as main_m3.sh's score-file runs usable_score.py):
    python3 scripts/wholefile_score.py --out wholefile.csv --k 5 \\
        --sample-ids file_sample_ids.txt [--dev-ids pilot_dev_ids.txt] \\
        [--skipped M:instruct:<file> ...] [--identity M:instruct:<json> ... --source <json>] \\
        [--json wholefile.json] M:instruct:<dir> M:kg_only:<dir>
or again from that CSV:
    python3 scripts/wholefile_score.py --from-csv wholefile.csv --k 5 --sample-ids file_sample_ids.txt
"""

import argparse
import csv
import importlib.util
import json
import os
import re
import statistics
import sys
from collections import Counter, defaultdict

_SPEC = importlib.util.spec_from_file_location(
    "usable_score", os.path.join(os.path.dirname(os.path.abspath(__file__)), "usable_score.py"))
usable_score = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(usable_score)

ARMS = usable_score.ARMS
VALUES = ("cov", "mut")
NAMES = {"cov": "whole-file coverage", "mut": "whole-file mutation"}
# Each message the harness logs is "<prefix> <message> \n"; these messages start with a
# newline, so the line starts with the name. FunctionCoverageLOG / FunctionMutationLOG
# start with "Function" and do not match.
COVERAGE = re.compile(r"^CoverageLOG: ([\d.]+)%", re.M)
MUTATION = re.compile(r"^MutationLOG: ([\d.]+)%", re.M)
TIMEOUT = "MutationTimeout"
MUT_FAIL = re.compile(r"^MutationFAIL", re.M)
FIELDS = ["run", "arm", "instance", "repo", "sample", "outcome", "passed", "func_total",
          "func_done", "count_outcome", "target_count", "cov_outcome", "cov", "mut_outcome", "mut"]


def num(pattern, text):
    m = pattern.search(text)
    return float(m.group(1)) if m else None


def classify_file(block, outcome):
    """((cov_outcome, cov), (mut_outcome, mut)) for one sample's block, given its
    usable_score outcome."""
    if outcome.startswith("zero"):
        return ("zero", 0.0), ("zero", 0.0)
    if usable_score.PASSED not in block:
        # usable_score's unknown outcome for a suite that never passed (harness error, cut off).
        name = outcome if outcome.startswith("unknown") else "unknown_cut_off"
        return (name, None), (name, None)
    cov = num(COVERAGE, block)
    cov_res = ("score", cov) if cov is not None else ("unknown_no_coverage", None)
    if usable_score.STARTED not in block:
        return cov_res, ("unknown_not_started", None)
    if TIMEOUT in block:
        return cov_res, ("unknown_mutation_incomplete", None)
    if MUT_FAIL.search(block):
        return cov_res, ("unknown_mutation_failed", None)
    mut = num(MUTATION, block)
    return cov_res, (("score", mut) if mut is not None else ("unknown_mutation_killed", None))


def collect(specs, k, used=None):
    """usable_score.collect's rows, each with the whole-file values of its sample, read
    from the same log usable_score chose for the instance."""
    used = {} if used is None else used
    rows, notes = usable_score.collect(specs, k, used)
    blocks = {}
    for (run, arm), logs in used.items():
        for instance, path in logs.items():
            blocks[(run, arm, instance)] = usable_score.read_log(path)[0]
    out = []
    for r in rows:
        bs = blocks.get((r["run"], r["arm"], r["instance"]), [])
        if r["sample"] < len(bs) and r["outcome"] != "unknown_missing":
            (co, cv), (mo, mv) = classify_file(bs[r["sample"]], r["outcome"])
        else:
            (co, cv), (mo, mv) = ("unknown_missing", None), ("unknown_missing", None)
        out.append({f: r.get(f) for f in FIELDS[:11]}
                   | {"cov_outcome": co, "cov": cv, "mut_outcome": mo, "mut": mv})
    return out, notes


def load(path):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for c in ("func_total", "func_done", "target_count", "cov", "mut"):
            r[c] = float(r[c]) if r.get(c) not in ("", None) else None
        for c in ("sample", "passed"):
            r[c] = int(r[c])
    return rows


def read_ids(path):
    with open(path) as f:
        return {l.strip() for l in f if l.strip() and not l.startswith("#")}


def usable_pairs(per, v, k, unknown_as_zero=False):
    """{instance: (instruct, kg_only)} usable means over k samples."""
    out = {}
    for i, arms in per.items():
        means = []
        for arm in ARMS:
            vals = []
            for r in arms[arm]:
                if r[f"{v}_outcome"] in ("score", "zero"):
                    vals.append(r[v])
                elif unknown_as_zero:
                    vals.append(0.0)
            if len(vals) < k:
                break
            means.append(statistics.mean(vals))
        else:
            out[i] = tuple(means)
    return out


def both_pass_pairs(per, v):
    out = {}
    for i, arms in per.items():
        means = []
        for arm in ARMS:
            vals = [r[v] for r in arms[arm] if r[f"{v}_outcome"] == "score"]
            if not vals:
                break
            means.append(statistics.mean(vals))
        else:
            out[i] = tuple(means)
    return out


def summarise(pairs):
    if len(pairs) < 2:
        return {"instances": len(pairs)}
    diffs = [kg - ins for ins, kg in pairs.values()]
    lo, hi = usable_score.boot_ci(diffs)
    return {"instances": len(pairs),
            "instruct": statistics.mean(p[0] for p in pairs.values()),
            "kg_only": statistics.mean(p[1] for p in pairs.values()),
            "mean_d": statistics.mean(diffs), "ci95_mean_d": [lo, hi]}


def analyse(rows, k, sample, dev=None, skipped=None):
    if dev is not None and sample & dev:
        raise SystemExit(f"{len(sample & dev)} sample ids are development ids; the sample is "
                         "drawn from the confirmatory population")
    skipped = skipped or {}
    result = {}
    for run in sorted({r["run"] for r in rows}):
        sel = [r for r in rows if r["run"] == run]
        per = defaultdict(lambda: defaultdict(list))
        for r in sel:
            per[r["instance"]][r["arm"]].append(r)
        outside = sorted(set(per) - sample)
        too_long = usable_score.rule4_excluded(run, per, skipped)
        both = {i: a for i, a in per.items()
                if i in sample and all(arm in a for arm in ARMS) and i not in too_long}
        status = {i: usable_score.eligibility([r for arm in ARMS for r in a[arm]])
                  for i, a in both.items()}
        elig = {i: a for i, a in both.items() if status[i] == "eligible"}
        res = {"sample_ids": len(sample), "logged_outside_sample": len(outside),
               "rule4_excluded": len(too_long & sample),
               "in_both_arms": len(both), "status": dict(Counter(status.values())),
               "not_in_both_arms": len(sample - set(both) - too_long)}
        mine = [r for i in elig for arm in ARMS for r in elig[i][arm]]
        res["outcomes"] = {v: {arm: dict(Counter(r[f"{v}_outcome"] for r in mine if r["arm"] == arm))
                               for arm in ARMS} for v in VALUES}
        comp = {arm: Counter() for arm in ARMS}
        by_repo = defaultdict(lambda: {arm: Counter() for arm in ARMS})
        for r in mine:
            if r["mut_outcome"] == "score" or r["mut_outcome"] in (
                    "unknown_mutation_incomplete", "unknown_mutation_failed", "unknown_mutation_killed"):
                finished = r["mut_outcome"] == "score"
                for c in (comp[r["arm"]], by_repo[r["repo"]][r["arm"]]):
                    c["started"] += 1
                    c["finished"] += finished
        res["completion"] = {arm: dict(comp[arm]) for arm in ARMS}
        res["completion_by_repo"] = {repo: {arm: dict(c[arm]) for arm in ARMS}
                                     for repo, c in sorted(by_repo.items())}
        for v in VALUES:
            res[v] = {"usable": summarise(usable_pairs(elig, v, k)),
                      "usable_unknown_as_zero": summarise(usable_pairs(elig, v, k, True)),
                      "both_pass": summarise(both_pass_pairs(elig, v))}
        result[run] = res
    return result


def fmt(s):
    if "mean_d" not in s:
        return f"{s['instances']:5}  too few instances"
    lo, hi = s["ci95_mean_d"]
    return (f"{s['instances']:5}  {s['instruct']:8.1f} {s['kg_only']:8.1f}  "
            f"{s['mean_d']:+6.1f} [{lo:+.1f}, {hi:+.1f}]")


def report(result):
    for run, res in result.items():
        print(f"\n######## {run}")
        print(f"\n1. Instances: {res['sample_ids']} in the sample; {res['in_both_arms']} in both "
              f"arms and not excluded; rule 4: {res['rule4_excluded']}; neither: "
              f"{res['not_in_both_arms']}; logged outside the sample (ignored): "
              f"{res['logged_outside_sample']}")
        for s, n in sorted(res["status"].items(), key=lambda x: -x[1]):
            print(f"   {n:5}  {s}")
        print("\n2. Sample values, eligible instances (share of the arm's samples)")
        for v in VALUES:
            print(f"   {NAMES[v]}")
            o = res["outcomes"][v]
            for name in sorted(set(o["instruct"]) | set(o["kg_only"])):
                cells = [f"{o[a].get(name, 0) / max(1, sum(o[a].values())):9.1%}" for a in ARMS]
                print(f"     {name:30} {cells[0]} {cells[1]}")
        print("\n3. Whole-file mutation completion: finished / started")
        for arm in ARMS:
            c = res["completion"][arm]
            print(f"   {arm:9} {c.get('finished', 0)} / {c.get('started', 0)}")
        for repo, c in res["completion_by_repo"].items():
            cells = "   ".join(f"{a} {c[a].get('finished', 0)}/{c[a].get('started', 0)}" for a in ARMS)
            print(f"   {repo:28} {cells}")
        print("\n4. kg_only minus instruct, per instance (95% bootstrap interval; descriptive)")
        print(f"   {'':52} {'inst.':>5}  {'instruct':>8} {'kg_only':>8}  {'diff':>6}")
        for v in VALUES:
            print(f"   {NAMES[v] + ', usable (any unknown: left out)':52} {fmt(res[v]['usable'])}")
            print(f"   {NAMES[v] + ', usable, unknown as 0':52} {fmt(res[v]['usable_unknown_as_zero'])}")
            print(f"   {NAMES[v] + ', both-pass (measured samples)':52} {fmt(res[v]['both_pass'])}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="*", help="RUN:ARM:DIR of the whole-file pass's logs")
    ap.add_argument("--out", help="write the per-sample CSV here")
    ap.add_argument("--from-csv", help="analyse a CSV this script wrote earlier")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--sample-ids", required=True, help="file_sample_ids.txt")
    ap.add_argument("--dev-ids", help="pilot_dev_ids.txt: refused if it overlaps the sample")
    ap.add_argument("--skipped", action="append", default=[], metavar="RUN:ARM:FILE")
    ap.add_argument("--identity", action="append", default=[], metavar="RUN:ARM:JSON")
    ap.add_argument("--source", metavar="JSON")
    ap.add_argument("--json", help="write the results here")
    args = ap.parse_args(argv)
    if args.from_csv:
        rows = load(args.from_csv)
    else:
        if not args.runs or not args.out:
            ap.error("give RUN:ARM:DIR runs and --out, or --from-csv")
        if args.identity and not args.source:
            ap.error("--identity needs --source")
        used = {}
        rows, notes = collect(args.runs, args.k, used)
        print("\n".join(notes))
        if not rows:
            raise SystemExit("No full-setting samples found.")
        if args.identity:
            summary, _, problems = usable_score.check_identity(
                used, usable_score.parse_identities(args.identity), json.loads(args.source))
            if problems:
                print(f"\nRun identity: {len(problems)} problem(s); nothing written.", file=sys.stderr)
                for p in problems[:30]:
                    print(f"  {p}", file=sys.stderr)
                raise SystemExit(1)
            print("\nRun identity: every scored log traced to its prediction row; all match.")
        else:
            print("\nRun identity: NOT checked (no --identity).")
        with open(args.out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            w.writeheader()
            w.writerows(rows)
        print(f"Wrote {args.out} ({len(rows)} samples), md5 {usable_score.md5_of(args.out)}")
    result = analyse(rows, args.k, read_ids(args.sample_ids),
                     read_ids(args.dev_ids) if args.dev_ids else None,
                     usable_score.read_skipped(args.skipped))
    report(result)
    if args.json:
        with open(args.json, "w") as f:
            json.dump(result, f, indent=1, sort_keys=True)
        print(f"\nWrote {args.json}")


if __name__ == "__main__":
    main()
