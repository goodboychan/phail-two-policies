#!/usr/bin/env python3
"""The three study checkpoints on 40 other simulator tasks, five runs each in a drawn order.

Not a registered analysis. It computes the numbers named in the Deviations entry "the three images on 40 other
simulator tasks" of PREREGISTRATION.md. It reads the episode records with the checks of `sim_compare.py`, which
must sit in the same folder together with the registered `prereg_analysis.py`.

    sim4_compare.py report --root DIR --queue-log LOG --order ORDER
    sim4_compare.py selftest

ORDER is the drawn order of the runs: one line per place, "PP ARM", places 01 to 15, each arm five times. LOG is
the log of the queue script `sim4_q.sh`. The run of a place is the try that the log marks as counting
(`rl-sim4-PP-ARM`, or `rl-sim4-PP-ARM-b` if the first try did not count); its start line must name the arm and
the registered image of the arm. A place without such a try has no run. Nothing is printed before the queue has
ended. A run NAME is six client folders DIR/NAME-1 .. DIR/NAME-6, each with one episode of each of the 40 tasks.
The report is refused, and nothing is printed, if a record fails a check of `sim_compare.py`, or if two episode
records are the same file.

The unit is the run; its total is its number of successes of 240. For a pair of arms the test is the exact
two-sided permutation test on the run totals, at 0.05: the statistic is the difference of the two arms' mean
totals, and the p-value is the share of all ways of dividing the runs of the two arms into two groups of the
sizes seen whose difference is at least as large, in either direction. The sequence is fixed: mix against droid
first (Hr1), and mix against polaris (Hr2) only if Hr1 is rejected. polaris against droid (Sr1) is reported with
the same test, without correction. A place without a run is left out. A comparison with an arm that has no run
is not estimable. For a pair that is not tested, no p-value is computed or printed.
"""
import argparse
import contextlib
import io
import itertools
import json
import os
import random
import re
import statistics
import sys
import tempfile
from fractions import Fraction

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sim_compare as sc  # noqa: E402

pa = sc.pa
RunError = sc.RunError
ARMS = sc.ARMS
CLIENTS = sc.CLIENTS
PLACES, PER_ARM = 15, 5
TASKS = (
    "AnimalsInBinTask", "BananaInBowlTask", "BananaOnPlateTask", "BananasInBinThreeTotalTask",
    "BananasInCrateTask", "BigPumpkinInBinTask", "BlocksInBinTask", "BowlStackingLeftOnRightTask",
    "ButterAboveRaisinTask", "ClampInRightBinTask", "CoffeePotInBinTask", "CubesAndBlocksInBinTask",
    "FoodPacking2BoxesTask", "FoodPacking2CansTask", "FoodPackingByColorTask", "FruitsGreenLimesOnPlateTask",
    "FruitsMovingOrangeOrLimeTask", "FruitsOnPlate3Task", "FruitsOnPlateTask", "GrabAFruitTask",
    "MarkerInMugTask", "MouseOnKeyboardTask", "MustardAboveRaisinTask", "MustardInLeftBinTask",
    "NonHammerToolsInRightBinTask", "OneBottleInSquarePailTask", "PickDrillTask", "PutBowlOnShelfTopTask",
    "ReorientAllMugsTask", "ReorientWhiteMugsTask", "RubiksCubeRightOfBowlTask", "RubiksCubeTask",
    "StackWhiteMugsTask", "StackYellowOnRedTask", "TakeMeasuringSpoonOutTask", "ToolOrganizationTask",
    "ToolsPickingDrillTask", "ToolsPickingHammerTask", "UtensilsInMugTask", "WhiteMugsInBinTask",
)
# the tasks of this list that the competition's final board ran
BOARD = (
    "BananaOnPlateTask", "BowlStackingLeftOnRightTask", "CubesAndBlocksInBinTask", "FoodPacking2BoxesTask",
    "FoodPacking2CansTask", "FruitsGreenLimesOnPlateTask", "FruitsMovingOrangeOrLimeTask", "FruitsOnPlate3Task",
    "GrabAFruitTask", "MarkerInMugTask", "MouseOnKeyboardTask", "OneBottleInSquarePailTask", "RubiksCubeTask",
    "StackYellowOnRedTask", "UtensilsInMugTask",
)
MUGS = ("MarkerInMugTask", "UtensilsInMugTask")
PAIRS = (("Hr1", "mix", "droid"), ("Hr2", "mix", "polaris"), ("Sr1", "polaris", "droid"))


def read_order(path, places=PLACES, per_arm=PER_ARM):
    """[(place, arm)] of the drawn order: places 01.., each arm per_arm times."""
    lines = open(path, encoding="ascii").read().split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    out = []
    for i, ln in enumerate(lines, start=1):
        m = re.fullmatch(r"([0-9]{2}) (droid|polaris|mix)", ln)
        if not m or int(m.group(1)) != i:
            raise RunError(f"the order file: line {i} is not 'PP ARM' with its own place")
        out.append((m.group(1), m.group(2)))
    if len(out) != places or any(sum(a == arm for _, a in out) != per_arm for arm in ARMS):
        raise RunError(f"the order file does not hold {places} places with each arm {per_arm} times")
    return out


START_RE = re.compile(r"^QRUN start (\S+) \(([a-z]+), sha256:([0-9a-f]{64})\) ")
END_RE = re.compile(r"^QRUN end (\S+) .* VERDICT (counts|failed)$")


NORUN_RE = re.compile(r"^NORUN ([0-9]{2}) ([a-z]+)$")


def runs_of_queue(log_path, order, digests=None):
    """{place: the name of the try that counts, or None}, from the log of sim4_q.sh.

    The queue must have ended: the last line of the log is its end line. Every place must be accounted for: it
    has a try that counts, or the line "NORUN PP ARM" that the queue writes when both tries are used up, before
    it starts the next try. A try
    that was started and has no end line that says "counts" is used up, as the queue script has it. The tries
    must have been started in the drawn order, the second try of a place after its first."""
    digests = digests or {a: d.split(":", 1)[1] for a, d in pa.ARM_DIGEST.items()}
    lines = [ln.replace("\r", "") for ln in open(log_path, encoding="utf-8", newline="").read().split("\n")]
    while lines and lines[-1] == "":
        lines.pop()
    if not lines or not lines[-1].startswith("sim4 queue ENDED "):
        raise RunError("the queue has not ended: the last line of its log is not its end line")
    arm_of = {f"rl-sim4-{pp}-{a}{suffix}": a for pp, a in order for suffix in ("", "-b")}
    rank = {f"rl-sim4-{pp}-{a}{suffix}": 2 * i + k for i, (pp, a) in enumerate(order) for k, suffix in enumerate(("", "-b"))}
    starts, verdicts, norun, seq, running, ended = {}, {}, {}, [], None, False
    for at, ln in enumerate(lines):
        if ln.startswith("sim4 queue start "):
            running, ended = None, False  # a try that was running when the queue stopped has no end line
        elif ln.startswith("sim4 queue ENDED "):
            running, ended = None, True
        elif ended and ln.startswith(("QRUN ", "NORUN")):  # an ended queue writes about a try only after a new start
            raise RunError("the queue's log has a line about a try after the queue's end line and before a new start")
        m = START_RE.match(ln)
        if m:
            if m.group(1) in starts:
                raise RunError(f"the queue's log has two start lines for {m.group(1)}")
            starts[m.group(1)] = (m.group(2), m.group(3))
            seq.append(m.group(1))
            running = m.group(1)  # a try before it without an end line was cut short and is used up
        elif ln.startswith("QRUN start "):
            raise RunError("the queue's log has a start line that cannot be read")
        m = END_RE.match(ln)
        if m:
            if m.group(1) in verdicts:
                raise RunError(f"the queue's log has two end lines for {m.group(1)}")
            if m.group(1) != running:  # the queue runs one try at a time: an end line belongs to the last start
                raise RunError("the queue's log has an end line that does not follow the start line of its try")
            verdicts[m.group(1)] = m.group(2)
            running = None
        elif ln.startswith("QRUN end "):
            raise RunError("the queue's log has an end line that cannot be read")
        m = NORUN_RE.match(ln)
        if m:
            if (m.group(1), m.group(2)) not in order or m.group(1) in norun:
                raise RunError("the queue's log has a NORUN line for a place that is not in the order, or two for one place")
            norun[m.group(1)] = len(seq)  # how many tries had been started when the line was written
            running = None
        elif ln.startswith("NORUN"):
            raise RunError("the queue's log has a NORUN line that cannot be read")
    if set(starts) - set(arm_of):
        raise RunError("the queue's log names a try that the queue script does not make")
    for name, (arm, dg) in starts.items():
        if arm != arm_of[name] or dg != digests[arm]:
            raise RunError(f"the start line of {name} does not name its arm and the registered image of that arm")
    if [rank[n] for n in seq] != sorted(rank[n] for n in seq):
        raise RunError("the tries were not started in the drawn order")
    out = {}
    for pp, a in order:
        first, second = f"rl-sim4-{pp}-{a}", f"rl-sim4-{pp}-{a}-b"
        if second in starts and (first not in starts or verdicts.get(first) == "counts"):
            raise RunError(f"place {pp} has a second try without a first try that was used up")
        # the first try that counts is the place's run
        out[pp] = first if verdicts.get(first) == "counts" else second if verdicts.get(second) == "counts" else None
        if out[pp] is None and not (first in starts and second in starts and pp in norun
                                    and norun[pp] == seq.index(second) + 1):
            # the queue writes the line before it goes on: no other try is started between the second try and it
            raise RunError(f"place {pp} has no run that counts, and the log does not show both tries used up and "
                           f"then its NORUN line, before the next try")
        if out[pp] is not None and pp in norun:
            raise RunError(f"place {pp} has a run that counts and a NORUN line")
    return out


def perm_test(xa, xb):
    """Exact two-sided permutation test of the difference of the mean totals. Returns (count, ways, least): the
    number of divisions of the pooled totals into groups of the sizes seen whose difference of means is at least
    as large as the one seen, in either direction; the number of all divisions; and the number of divisions with
    the largest difference that these totals can give (least / ways is the smallest p-value they can give).
    With groups of different sizes the two directions are not mirror images, so least can be 1. Integers only."""
    na, nb = len(xa), len(xb)
    if na == 0 or nb == 0:
        raise ValueError("an arm without a run cannot be tested")
    pool = list(xa) + list(xb)
    tot = sum(pool)
    obs = abs(sum(xa) * nb - sum(xb) * na)  # |mean a - mean b| times na * nb
    stats = []
    for idx in itertools.combinations(range(na + nb), na):
        sa = sum(pool[i] for i in idx)
        stats.append(abs(sa * nb - (tot - sa) * na))
    top = max(stats)
    return sum(x >= obs for x in stats), len(stats), sum(x == top for x in stats)


def describe(totals, a, b):
    """The numbers of a pair that are given without a test: the totals of the runs and the difference of means."""
    xa, xb = totals.get(a) or [], totals.get(b) or []
    if not xa or not xb:
        return {"a": a, "b": b, "estimable": False}
    return {"a": a, "b": b, "estimable": True, "totals_a": list(xa), "totals_b": list(xb),
            "mean_diff": Fraction(sum(xa), len(xa)) - Fraction(sum(xb), len(xb))}


def compare(totals, a, b):
    res = describe(totals, a, b)
    if not res["estimable"]:
        return res
    count, ways, least = perm_test(res["totals_a"], res["totals_b"])
    res.update(count=count, ways=ways, p=Fraction(count, ways), smallest=Fraction(least, ways))
    res["rejected"] = res["p"] < Fraction(pa.ALPHA).limit_denominator(1000)
    res["direction"] = "ahead" if res["mean_diff"] > 0 else "behind" if res["mean_diff"] < 0 else "even"
    return res


def order_text(means):
    """The arms from the lowest mean total to the highest, with = between equal means."""
    arms = sorted(means, key=lambda a: (means[a], ARMS.index(a)))
    out = arms[0]
    for prev, a in zip(arms, arms[1:]):
        out += (" = " if means[a] == means[prev] else " < ") + a
    return out


def sign(x):
    return "+" if x > 0 else "-" if x < 0 else "0"


def compute(order, runs, tasks=TASKS, board=BOARD, mugs=MUGS, clients=CLIENTS):
    """order: [(place, arm)]. runs: {place: successes per task of its run, or None if the place has no run}."""
    places = [{"place": pp, "arm": a, "total": None if runs.get(pp) is None else sum(runs[pp].values())}
              for pp, a in order]
    totals = {a: [p["total"] for p in places if p["arm"] == a and p["total"] is not None] for a in ARMS}
    h1 = compare(totals, "mix", "droid")
    gate = h1["estimable"] and h1["rejected"]  # Hr2 is open only if Hr1 is rejected
    h2 = compare(totals, "mix", "polaris") if gate else describe(totals, "mix", "polaris")
    s1 = compare(totals, "polaris", "droid")
    have = [a for a in ARMS if totals[a]]
    means = {a: Fraction(sum(totals[a]), len(totals[a])) for a in have}
    per_task = {t: {a: sum(runs[pp][t] for pp, arm in order if arm == a and runs.get(pp) is not None) for a in have}
                for t in tasks}
    eps = {a: clients * len(totals[a]) for a in have}  # episodes of one task over the arm's runs
    by_task = {}
    for _, a, b in PAIRS:
        if a in have and b in have:
            # the arms can have different numbers of runs, so the shares are compared, as whole numbers
            d = [per_task[t][a] * eps[b] - per_task[t][b] * eps[a] for t in tasks]
            by_task[(a, b)] = (sum(x > 0 for x in d), sum(x < 0 for x in d), sum(x == 0 for x in d))
    part = lambda ts: {a: (sum(per_task[t][a] for t in ts), eps[a] * len(ts)) for a in have}
    rest = tuple(t for t in tasks if t not in board)
    return {"episodes": len(tasks) * clients, "places": places, "totals": totals, "means": means,
            "sd": {a: statistics.stdev(totals[a]) if len(totals[a]) > 1 else None for a in have},
            "h1": h1, "h2": h2, "h2_gate": gate, "h2_tested": gate and h2["estimable"], "s1": s1,
            "order": order_text(means) if len(have) == len(ARMS) else None,
            "signs": {(a, b): sign(means[a] - means[b]) for _, a, b in PAIRS if a in have and b in have},
            "per_task": per_task, "eps": eps, "by_task": by_task,
            "by_run": {t: [None if runs.get(pp) is None else runs[pp][t] for pp, _ in order] for t in tasks},
            "board": part(board), "rest": part(rest), "n_board": len(board), "n_rest": len(rest),
            "mugs": {t: {a: (per_task[t][a], eps[a]) for a in have} for t in mugs if t in per_task}}


def fmt_p(res):
    return f"{res['count']}/{res['ways']} = {float(res['p']):.4f}"


def show(res, label, tested=True):
    a, b = res["a"], res["b"]
    head = f"  {label} {a} vs {b}"
    if not res["estimable"]:
        print(f"{head}: not estimable, an arm has no run that counts")
        return
    desc = (f"run totals {a} {res['totals_a']}, {b} {res['totals_b']}; difference of the mean totals "
            f"{float(res['mean_diff']):+.2f}")
    if not tested:
        print(f"{head} (not tested): {desc}")
        return
    print(f"{head}: {desc}")
    print(f"    exact two-sided permutation p {fmt_p(res)} (the smallest that these totals can give: "
          f"{float(res['smallest']):.4f})")


def verdict(res):
    return ("REJECTED, " + res["a"] + " " + res["direction"]) if res["rejected"] else "not rejected"


def render(res, names):
    n = res["episodes"]
    print("THE THREE CHECKPOINTS ON 40 OTHER SIMULATOR TASKS, FIVE RUNS EACH (not registered; Deviations)")
    print("runs in the drawn order")
    for p in res["places"]:
        if p["total"] is None:
            print(f"  place {p['place']} {p['arm']:<8} no run that counts")
        else:
            print(f"  place {p['place']} {p['arm']:<8} run {names[p['place']]}: {p['total']}/{n}")
    print("by arm")
    for a in ARMS:
        if a not in res["means"]:
            print(f"  {a:<8} no run that counts")
            continue
        sd = res["sd"][a]
        print(f"  {a:<8} runs {len(res['totals'][a])}, totals {res['totals'][a]}, mean {float(res['means'][a]):.2f}, "
              + ("standard deviation not defined" if sd is None else f"standard deviation {sd:.2f}"))
    print("\nfixed sequence over runs (mix vs polaris is tested only if mix vs droid is rejected)")
    show(res["h1"], "Hr1")
    if res["h1"]["estimable"]:
        print(f"  Hr1 {verdict(res['h1'])} at {pa.ALPHA}")
    if res["h2_gate"]:
        show(res["h2"], "Hr2")
        if res["h2_tested"]:
            print(f"  Hr2 {verdict(res['h2'])} at {pa.ALPHA}")
    else:
        print("  Hr2 not tested")
        show(res["h2"], "mix-polaris", tested=False)
    print("\nsecondary, without correction")
    show(res["s1"], "Sr1")
    print("\ndescriptions, without a test")
    if res["order"] is None:
        print("  order of the mean totals: not given, an arm has no run that counts")
    else:
        print(f"  order of the mean totals: {res['order']}")
    for (a, b), s in res["signs"].items():
        print(f"  sign of the difference of the mean totals, {a} minus {b}: {s}")
    for (a, b), (up, down, same) in res["by_task"].items():
        print(f"  tasks on which {a} has a higher share of successes than {b}: {up}, a lower share {down}, "
              f"the same share {same}")
    have = [a for a in ARMS if a in res["means"]]
    cell = lambda v: f"{v[0]}/{v[1]}"
    print(f"  the {res['n_rest']} tasks that the board did not run: "
          + ", ".join(f"{a} {cell(res['rest'][a])}" for a in have))
    print(f"  the {res['n_board']} tasks that the board ran: " + ", ".join(f"{a} {cell(res['board'][a])}" for a in have))
    for t, c in res["mugs"].items():
        print(f"  {t}: " + ", ".join(f"{a} {cell(c[a])}" for a in have))
    print(f"\nsuccesses by task over the runs of each arm ({', '.join(f'{a} of {res['eps'][a]}' for a in have)})")
    for t, c in res["per_task"].items():
        print(f"  {t:<34} " + " ".join(f"{c[a]:3d}" for a in have))
    print("\nsuccesses of 6 by task and run, runs in the drawn order (" + " ".join(p["arm"][0] for p in res["places"])
          + "; d droid, p polaris, m mix; - no run)")
    for t, c in res["by_run"].items():
        print(f"  {t:<34} " + " ".join("-" if v is None else str(v) for v in c))


def cmd_report(args, digests=None):
    order = read_order(args.order)
    names = runs_of_queue(args.queue_log, order, digests)
    runs, files = {}, []
    for pp, _ in order:
        if names[pp] is None:
            runs[pp] = None
            continue
        runs[pp], fs = sc.load_run(args.root, names[pp], tasks=TASKS)
        files += fs
    if len(set(files)) != len(files):
        raise RunError("two episode records are the same file")
    if all(r is None for r in runs.values()):
        raise RunError("no place has a run")
    res = compute(order, runs)
    body = io.StringIO()
    with contextlib.redirect_stdout(body):
        render(res, names)
    print(f"order of the runs: sha256 {pa.sha256_file(args.order)}; queue log: sha256 {pa.sha256_file(args.queue_log)}\n")
    print(body.getvalue(), end="")
    return res


def selftest(args=None):
    # the exact test, checked by hand: pool 3 1 | 2 0, means 2 and 1; of the 6 divisions, 4 differ by 1 or more
    assert perm_test([3, 1], [2, 0]) == (4, 6, 2)
    assert perm_test([9, 8, 7, 6, 5], [4, 3, 2, 1, 0]) == (2, 252, 2)     # five against five, fully apart
    assert perm_test([9, 8, 7, 6], [3, 2, 1, 0]) == (2, 70, 2)
    # groups of different sizes: 9 8 7 6 | 2 1 0 differ by 6.5, the opposite division 9 8 7 | 6 2 1 0 by 5.75,
    # so only one division of 35 is as far apart as the one seen
    assert perm_test([9, 8, 7, 6], [2, 1, 0]) == (1, 35, 1) and perm_test([2, 1, 0], [9, 8, 7, 6]) == (1, 35, 1)
    assert perm_test([9, 8, 7, 6, 5], [3, 2, 1, 0]) == (1, 126, 1)
    # 4 4 4 0 | 8 8 8: means 3 and 8; the opposite division 8 8 8 4 | 4 4 0 gives 7 and 8/3: 5 against 4.33
    assert perm_test([4, 4, 4, 0], [8, 8, 8]) == (1, 35, 1)
    assert perm_test([5, 5, 5], [5, 5, 5]) == (20, 20, 20) and perm_test([1], [2]) == (2, 2, 2)
    assert perm_test([4, 0], [2, 2]) == (6, 6, 4)   # equal means: all 6 count; 4 divisions (4 2 | 0 2) differ by 2
    c, w, _ = perm_test([10, 12, 14, 16, 18], [11, 13, 15, 17, 19])        # against a slow count of the same thing
    slow = sum(abs(sum(g) / 5 - (145 - sum(g)) / 5) >= 1 - 1e-9
               for g in itertools.combinations([10, 12, 14, 16, 18, 11, 13, 15, 17, 19], 5))
    assert (c, w) == (slow, 252)
    # ties in the pool: every division is counted once, by position. 2 2 | 2 1: the three divisions that put the
    # 1 into the second group give +0.5, the three others -0.5, so all six are as far apart as the one seen
    assert perm_test([2, 2], [2, 1]) == (6, 6, 6) and perm_test([3, 2], [2, 1]) == (4, 6, 4)
    # a slow check of unequal groups with floating point, on random totals
    chk = random.Random(5)
    for _ in range(40):
        na, nb = chk.choice([(5, 5), (5, 4), (4, 5), (4, 3), (3, 5), (2, 5), (1, 4)])
        xa, xb = [chk.randrange(40, 100) for _ in range(na)], [chk.randrange(40, 100) for _ in range(nb)]
        pool, obs = xa + xb, abs(sum(xa) / na - sum(xb) / nb)
        ds = [abs(sum(pool[i] for i in g) / na - sum(pool[i] for i in range(na + nb) if i not in g) / nb)
              for g in itertools.combinations(range(na + nb), na)]
        assert perm_test(xa, xb) == (sum(d >= obs - 1e-9 for d in ds), len(ds), sum(d >= max(ds) - 1e-9 for d in ds))
    r = compare({"mix": [80, 81, 82, 83, 84], "droid": [60, 61, 62, 63, 64]}, "mix", "droid")
    assert r["rejected"] and r["direction"] == "ahead" and r["p"] == Fraction(2, 252) and r["mean_diff"] == 20
    r = compare({"mix": [80, 81, 82, 83], "droid": [60, 61, 62]}, "mix", "droid")
    assert r["rejected"] and r["p"] == Fraction(1, 35) and r["smallest"] == Fraction(1, 35)       # 0.029
    r = compare({"mix": [70, 71, 72], "droid": [60, 61, 62]}, "mix", "droid")
    assert not r["rejected"] and r["p"] == Fraction(2, 20) and r["smallest"] == Fraction(2, 20)   # three and three
    r = compare({"mix": [60, 61, 62, 63, 64], "droid": [80, 81, 82, 83, 84]}, "mix", "droid")
    assert r["rejected"] and r["direction"] == "behind"
    assert not compare({"mix": [], "droid": [1, 2]}, "mix", "droid")["estimable"]
    assert set(describe({"mix": [1, 2], "polaris": [3]}, "mix", "polaris")) == {"a", "b", "estimable", "totals_a",
                                                                                "totals_b", "mean_diff"}
    assert order_text({"droid": Fraction(44), "polaris": Fraction(44), "mix": Fraction(74)}) == "droid = polaris < mix"
    assert order_text({"droid": Fraction(9), "polaris": Fraction(5), "mix": Fraction(7)}) == "polaris < mix < droid"
    assert len(TASKS) == 40 == len(set(TASKS)) and set(BOARD) <= set(TASKS) and len(BOARD) == 15 and set(MUGS) <= set(BOARD)
    here = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sim4_tasks.json")
    if os.path.isfile(here):  # the published list is the list of this script
        assert sorted(json.load(open(here))["scores"]["per_task"]) == sorted(TASKS)
    assert not set(TASKS) & set(sc.TASKS)                                  # no task of the 40 tasks of section 1

    rng = random.Random(11)
    dg = {a: f"{i}" * 64 for i, a in enumerate(ARMS, start=1)}
    with tempfile.TemporaryDirectory() as tmp:
        truth = {}
        roots = iter(range(10 ** 6))

        def write(root, name, rate, skip=None, extra=None, nomark=None):
            truth[name] = {t: 0 for t in TASKS}
            for k in range(1, CLIENTS + 1):
                ts = list(TASKS) + ([extra] if k == 2 and extra else [])
                rng.shuffle(ts)
                for i, t in enumerate(ts):
                    if k == 3 and t == skip:
                        continue
                    d = os.path.join(root, f"{name}-{k}", "000000000000", f"{i:012d}")
                    os.makedirs(d)
                    s = rng.random() < rate(t)
                    if t in truth[name]:
                        truth[name][t] += int(s)
                    rec = {"eval.task": t, "eval.success": s}
                    if k == 4 and t == nomark:
                        del rec["eval.success"]
                    json.dump(rec, open(os.path.join(d, "static.json"), "w"))

        def start(name, arm, digest=None):
            return f"QRUN start {name} ({arm}, sha256:{digest or dg[arm]}) 2026-12-27T00:00:00Z"

        def end(name, v="counts"):
            return (f"QRUN end {name} rc 0 episodes 240 with a success mark 240, 700 min 2026-12-27T12:00:00Z; "
                    f"COMPLETE; server tracebacks 0 VERDICT {v}")

        def order_of(seed):
            arms = [a for a in ARMS for _ in range(PER_ARM)]
            random.Random(seed).shuffle(arms)
            return [(f"{i:02d}", a) for i, a in enumerate(arms, start=1)]

        def case(rates, order=None, log=None, ended=True, after=None, fail=(), kw=None):
            """rates: {arm: rate function}. fail: {place: number of failed tries (1 or 2)}."""
            order = order or order_of(1)
            fail, kw = dict(fail), kw or {}
            root = os.path.join(tmp, f"case{next(roots)}")
            os.makedirs(root)
            open(os.path.join(root, "order.txt"), "w").write("".join(f"{pp} {a}\n" for pp, a in order))
            lines, names = ["sim4 queue start 2026-12-27T00:00:00Z"], {}
            for pp, a in order:
                first = f"rl-sim4-{pp}-{a}"
                bad = fail.get(pp, 0)
                for i, name in enumerate((first, first + "-b")):
                    if i > bad:
                        break
                    write(root, name, rates[a], **(kw.get(pp, {}) if i == bad else {}))
                    lines += [start(name, a), end(name, "failed" if i < bad else "counts")]
                    if i == bad:
                        names[pp] = name
                if bad == 2:
                    lines.append(f"NORUN {pp} {a}")
                    names[pp] = None
            lines = log(lines) if log else lines
            if ended:
                lines.append("sim4 queue ENDED 2027-01-04T00:00:00Z")
            open(os.path.join(root, "q.out"), "w").write("\n".join(lines) + "\n")
            if after:
                after(root)
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                res = cmd_report(argparse.Namespace(root=root, queue_log=os.path.join(root, "q.out"),
                                                    order=os.path.join(root, "order.txt")), digests=dg)
            return res, out.getvalue(), names, order

        def refused(*a, **k):
            try:
                case(*a, **k)
            except RunError:
                return True
            return False

        low, mid, high = (lambda t: 0.15), (lambda t: 0.3), (lambda t: 0.6)
        rates = {"droid": low, "polaris": mid, "mix": high}
        res, text, names, order = case(rates)
        tot = {pp: sum(truth[names[pp]].values()) for pp, _ in order}
        assert [p["total"] for p in res["places"]] == [tot[pp] for pp, _ in order]
        for a in ARMS:
            mine = [tot[pp] for pp, arm in order if arm == a]
            assert res["totals"][a] == mine and len(mine) == 5
            assert res["means"][a] == Fraction(sum(mine), 5) and abs(res["sd"][a] - statistics.stdev(mine)) < 1e-12
        assert res["h1"]["rejected"] and res["h1"]["p"] == Fraction(2, 252) and res["h2_tested"] and res["s1"]["rejected"]
        assert res["order"] == "droid < polaris < mix" and res["signs"][("mix", "droid")] == "+"
        t0 = TASKS[7]
        assert res["per_task"][t0]["mix"] == sum(truth[names[pp]][t0] for pp, a in order if a == "mix")
        assert res["eps"] == {a: 30 for a in ARMS}
        assert res["board"]["mix"] == (sum(res["per_task"][t]["mix"] for t in BOARD), 15 * 30)
        assert res["rest"]["droid"] == (sum(res["per_task"][t]["droid"] for t in TASKS if t not in BOARD), 25 * 30)
        assert res["board"]["mix"][0] + res["rest"]["mix"][0] == sum(res["totals"]["mix"])
        assert res["mugs"]["MarkerInMugTask"]["polaris"] == (res["per_task"]["MarkerInMugTask"]["polaris"], 30)
        up, down, same = res["by_task"][("mix", "droid")]
        assert up + down + same == 40 and up == sum(res["per_task"][t]["mix"] > res["per_task"][t]["droid"] for t in TASKS)
        assert "Hr1 REJECTED, mix ahead" in text and "Hr2 REJECTED" in text and "not registered" in text
        assert text.count("permutation p") == 3 and "2/252 = 0.0079" in text and text.count("place ") == 15
        assert f"run {names['01']}: {tot['01']}/240" in text and "order of the runs: sha256" in text
        assert res["by_run"][t0] == [truth[names[pp]][t0] for pp, _ in order]
        assert f"  {t0:<34} " + " ".join(str(truth[names[pp]][t0]) for pp, _ in order) in text
        if getattr(args, "show", False):
            print(text)
        # mix and droid alike: Hr1 is not rejected, so nothing of a test is computed for mix against polaris
        res, text, _, _ = case({"droid": mid, "polaris": low, "mix": mid}, order=order_of(2))
        if not res["h1"]["rejected"]:
            assert not res["h2_gate"] and not res["h2_tested"] and "Hr2 not tested" in text
            assert not ({"p", "count", "ways", "rejected", "direction", "smallest"} & set(res["h2"]))
            assert "mix-polaris mix vs polaris (not tested)" in text and text.count("permutation p") == 2
        # a first try that failed: the second try is the run; both failed: the place has no run and is left out
        res, text, names, order = case(rates, order=order_of(3), fail={"02": 1, "05": 2})
        assert names["02"].endswith("-b") and f"run {names['02']}:" in text and names["05"] is None
        gone = dict(order)["05"]
        assert len(res["totals"][gone]) == 4 and "place 05" in text and "no run that counts" in text
        assert res["eps"][gone] == 24 and sum(len(v) for v in res["totals"].values()) == 14
        pair = res["h1"] if gone in ("mix", "droid") else res["s1"]
        assert pair["ways"] == 126 and pair["smallest"] in (Fraction(1, 126), Fraction(2, 126))
        # an arm without any run: its comparisons are not estimable, no order is given
        five = [pp for pp, a in order_of(4) if a == "droid"]
        res, text, _, _ = case(rates, order=order_of(4), fail={pp: 2 for pp in five})
        assert not res["h1"]["estimable"] and not res["s1"]["estimable"] and not res["h2_gate"]
        assert res["order"] is None and "droid" not in res["means"] and text.count("permutation p") == 0
        assert "not estimable" in text and "order of the mean totals: not given" in text

        assert not refused(rates)
        assert refused(rates, ended=False)                                                  # the queue has not ended
        assert refused(rates, log=lambda ls: ls + [ls[2]])                                  # two end lines for a try
        assert refused(rates, log=lambda ls: ls + [ls[1]])                                  # two start lines for a try
        assert refused(rates, log=lambda ls: ls + [end("rl-sim4-16-mix")])                  # a try the queue does not make
        assert refused(rates, log=lambda ls: [ls[0]] + ls[2:])                              # an end line without a start line
        assert refused(rates, log=lambda ls: [ls[0], ls[1].replace("1" * 64, "9" * 64).replace("2" * 64, "9" * 64)
                                              .replace("3" * 64, "9" * 64)] + ls[2:])       # not the registered image
        o1 = order_of(1)
        wrong = "droid" if o1[0][1] != "droid" else "mix"
        assert refused(rates, log=lambda ls: [ls[0], ls[1].replace(f"({o1[0][1]}, sha256:{dg[o1[0][1]]})",
                                                                   f"({wrong}, sha256:{dg[wrong]})")] + ls[2:])
        # the log must account for every place
        n1 = f"rl-sim4-{o1[0][0]}-{o1[0][1]}"
        assert refused(rates, log=lambda ls: ls[:1] + [start(n1 + "-b", o1[0][1]), end(n1 + "-b")])   # one second try only
        assert refused(rates, log=lambda ls: ls[:-2])                                       # the last place has no line
        assert refused(rates, log=lambda ls: ls[:-1])                                       # its try has no end line
        assert refused(rates, ended=False, log=lambda ls: ls + ["sim4 queue ENDED t", "sim4 queue start t"])
        assert refused(rates, fail={"05": 2}, log=lambda ls: [x for x in ls if not x.startswith("NORUN")])
        assert refused(rates, fail={"05": 2}, log=lambda ls: ls + ["NORUN 05 " + dict(o1)["05"]])       # two NORUN lines
        assert refused(rates, log=lambda ls: ls + ["NORUN 05 " + dict(o1)["05"]])           # NORUN for a place with a run
        assert refused(rates, log=lambda ls: ls[:1] + ls[3:5] + ls[1:3] + ls[5:])           # not in the drawn order
        assert refused(rates, log=lambda ls: ls[:3] + [start(n1 + "-b", o1[0][1]), end(n1 + "-b")] + ls[3:])  # a second try after a run
        assert refused(rates, log=lambda ls: ls + ["QRUN start rl-sim4-99 broken"])         # a start line that cannot be read
        fail5 = dict(fail={"05": 2})
        five = f"rl-sim4-05-{dict(o1)['05']}"
        norun_first = lambda ls: [x for x in ls if not x.startswith("NORUN")][:1] + ["NORUN 05 " + dict(o1)["05"]] \
            + [x for x in ls if not x.startswith("NORUN")][1:]
        assert refused(rates, log=norun_first, **fail5)                                     # NORUN before the tries
        between = lambda ls: [x for x in ls if not x.startswith("NORUN")]
        mid = lambda ls: (lambda k: between(ls)[:k] + ["NORUN 05 " + dict(o1)["05"]] + between(ls)[k:])(
            between(ls).index(next(x for x in ls if x.startswith(f"QRUN start {five}-b "))))
        assert refused(rates, log=mid, **fail5)                                             # NORUN before the second try
        late = lambda ls: (lambda e: [x for x in ls if x != e] + [e])(next(x for x in ls if x.startswith(f"QRUN end {five} ")))
        assert refused(rates, log=late, **fail5)                                            # an end line after later tries
        assert not refused(rates, **fail5)
        after_norun = lambda ls: (lambda e: [x for x in ls if x != e][:[x for x in ls if x != e].index("NORUN 05 " + dict(o1)["05"]) + 1]
                                  + [e] + [x for x in ls if x != e][[x for x in ls if x != e].index("NORUN 05 " + dict(o1)["05"]) + 1:])(
            next(x for x in ls if x.startswith(f"QRUN end {five}-b ")))
        assert refused(rates, log=after_norun, **fail5)                                     # an end line after its NORUN
        restart_mid = lambda ls: ls[:2] + ["sim4 queue start t2"] + ls[2:]
        assert refused(rates, log=restart_mid)                               # an end line after a new start of the queue
        # the NORUN line of a place comes before the next try is started
        def norun_late(ls):
            line = "NORUN 05 " + dict(o1)["05"]
            rest = [x for x in ls if x != line]
            k = next(i for i, x in enumerate(rest) if x.startswith("QRUN start rl-sim4-06-"))
            return rest[:k + 1] + [line] + rest[k + 1:]
        assert refused(rates, log=norun_late, **fail5)                                      # NORUN after the next start
        norun_end = lambda ls: [x for x in ls if not x.startswith("NORUN")] + ["NORUN 05 " + dict(o1)["05"]]
        assert refused(rates, log=norun_end, **fail5)                                       # NORUN after all later tries
        # after the queue's end line nothing about a try follows without a new start
        assert refused(rates, log=lambda ls: ls[:2] + ["sim4 queue ENDED t"] + ls[2:])     # an end line after ENDED
        assert refused(rates, log=lambda ls: ls[:3] + ["sim4 queue ENDED t"] + ls[3:])     # a start line after ENDED
        assert refused(rates, log=lambda ls: ls + ["sim4 queue ENDED t", "NORUN 05 " + dict(o1)["05"]], **fail5)
        assert refused(rates, log=lambda ls: [x for x in ls if not x.startswith("NORUN")]
                       + ["sim4 queue ENDED t", "NORUN 05 " + dict(o1)["05"]], **fail5)     # NORUN after ENDED
        # a queue that had ended and is started again writes no line about a try
        assert not refused(rates, log=lambda ls: ls + [
            "sim4 queue ENDED t", "sim4 queue start t2",
            f"place {o1[0][0]} ({o1[0][1]}): {n1} counts (from an earlier start of the queue)"])
        # a second try that was cut short: the NORUN line is written after the new start, before the next place
        def cut_second(ls):
            e = next(x for x in ls if x.startswith(f"QRUN end {five}-b "))
            k = ls.index(e)
            return ls[:k] + ["sim4 queue start t2"] + ls[k + 1:]
        assert not refused(rates, log=cut_second, **fail5)
        # a first try that was cut short (no end line) is used up; the second try is the run
        cut = lambda ls: [x for x in ls if not (x.startswith("QRUN end ") and x.endswith("VERDICT failed"))]
        res, text, names, _ = case(rates, fail={"02": 1}, log=cut)
        assert names["02"].endswith("-b") and f"run {names['02']}:" in text
        res, text, names, _ = case(rates, fail={"02": 2}, log=cut)                          # both cut short: no run
        assert names["02"] is None and "place 02" in text
        # a queue that was started again: its lines about earlier tries change nothing
        again = lambda ls: ls[:5] + ["stop file found; queue ends before x", "sim4 queue start t2",
                                     f"place {o1[0][0]} ({o1[0][1]}): {n1} counts (from an earlier start of the queue)"] + ls[5:]
        assert not refused(rates, log=again)
        # started again after a place was used up: the queue writes its lines about that place, and no second NORUN
        assert not refused(rates, fail={"01": 2}, log=lambda ls: ls + [
            "stop file found; queue ends before x", "sim4 queue start t2",
            f"place 01 ({o1[0][1]}): {n1} was started before and did not count; it is used up",
            f"place 01 ({o1[0][1]}): {n1}-b was started before and did not count; it is used up"])
        assert refused(rates, kw={"03": {"skip": TASKS[5]}})                                # a task without an episode
        assert refused(rates, kw={"03": {"extra": sc.TASKS[0]}})                            # a task of the other list
        assert refused(rates, kw={"03": {"nomark": TASKS[9]}})                              # no success mark

        def linked(root):                                      # the clients of one run are links to another run's
            import shutil
            a, b = (f"rl-sim4-{pp}-{arm}" for pp, arm in o1[:2])
            for k in range(1, CLIENTS + 1):
                shutil.rmtree(os.path.join(root, f"{b}-{k}"))
                os.symlink(os.path.join(root, f"{a}-{k}"), os.path.join(root, f"{b}-{k}"))
        assert refused(rates, after=linked)
        for bad in ("01 mix\n" * 15, "".join(f"{i:02d} mix\n" for i in range(1, 16)),
                    "".join(f"{pp} {a}\n" for pp, a in o1[:14]), "".join(f"{pp}  {a}\n" for pp, a in o1),
                    "".join(f"{pp} {a}\n" for pp, a in o1) + "16 mix\n"):
            p = os.path.join(tmp, "bad-order.txt")
            open(p, "w").write(bad)
            try:
                read_order(p)
                raise AssertionError("a bad order file was accepted")
            except RunError:
                pass
    print("selftest ok")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("report")
    p.add_argument("--root", required=True)
    p.add_argument("--queue-log", required=True)
    p.add_argument("--order", required=True)
    p.set_defaults(fn=cmd_report)
    p = sub.add_parser("selftest")
    p.add_argument("--show", action="store_true", help="also print the report on the made-up data")
    p.set_defaults(fn=selftest)
    args = ap.parse_args()
    try:
        args.fn(args)
    except RunError as e:
        sys.exit(f"error: {e}")


if __name__ == "__main__":
    main()
