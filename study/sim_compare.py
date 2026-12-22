#!/usr/bin/env python3
"""The three study checkpoints compared in the simulator, one fresh run each.

Not a registered analysis. It computes the numbers named in the Deviations entry "the three images are run
again in the simulator" of PREREGISTRATION.md. It uses the exact tests of the registered `prereg_analysis.py`,
which must sit in the same folder.

    sim_compare.py report --root DIR --queue-log LOG
    sim_compare.py selftest

LOG is the log of the queue script `sim3_q.sh`. The run of an arm is the try that the queue's log marks as
counting (`rl-sim3-ARM`, or `rl-sim3-ARM-b` if the first try did not count): the first try whose end line says
"counts". An arm without such a try has no run. Nothing is printed before the queue has ended. A run NAME is six client folders DIR/NAME-1 .. DIR/NAME-6.
Each holds one episode of each of the 40 tasks, as a `static.json` two folders down, with the keys `eval.task`
and `eval.success`. The report is refused, and nothing is printed for any arm, if a client of a run has a
missing, repeated or unknown task, an episode without a success mark, or a record that names a key twice, or if
two episode records are the same file.

The unit is the task. For a pair of arms (a, b) and a task, the difference is the number of successes of a
minus that of b, each out of 6 episodes. The test is the exact two-sided sign test over the tasks whose
difference is not zero, at 0.05, in a fixed sequence: mix against droid first (Hs1), and mix against polaris
(Hs2) only if Hs1 is rejected. polaris against droid (Ss1) is reported with the same test, without correction.
A comparison with an arm that has no run is not estimable. If Hs1 is not estimable, Hs2 is not tested. For a
pair that is not tested, no count of tasks ahead or behind, no share and no p-value is computed or printed.
"""
import argparse
import re
import json
import os
import random
import sys
import tempfile
import contextlib
import io

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import prereg_analysis as pa  # noqa: E402

CLIENTS = 6
TASKS = (
    "AppleAndYogurtInBowlTask", "BagelsOnPlateTask", "BananaThenRubiksCubeTask", "BlockStackingOrderAgnosticTask",
    "BowlInBinTask", "CleanUpToysTask", "ClearOrganicObjectsTask", "ClutterPlasticTask", "CookingClearPlateTask",
    "DishesInBinTask", "FoodPacking1BoxesTask", "FoodPacking3CansTask", "FruitsOnionTask", "FruitsOnionToPlateTask",
    "HammersInLeftBinTask", "JugsOnShelfTask", "MoveBananaToBagelPlateTask", "PhoneOrRemoteInBinTask",
    "PickGlassesTask", "PickUpGreenObjectTask", "PinkSpoonInPotTask", "PlasticBottlesInSquarePailTask",
    "PutTwoMugsOnShelfTask", "RecycleCartonTask", "RecycleCartonsOnBoxTask", "ReorientJugTask",
    "RubiksCubeAndBananaTask", "RubiksCubeInFrontOfBowlTask", "RubiksCubeLeftOfBowlTask", "RubiksCubeThenBananaTask",
    "SauceBottlesCrateTask", "SmallPumpkinInBinTask", "SmartphoneInBinTask", "SpoonInMugTask", "SpoonsInPotTask",
    "TakeSpatulaOffShelfTask", "ThrowAwaySnacksTask", "ToyInBinTask", "YellowAndWhiteObjectsInBinTask",
    "YogurtInBowlTask",
)
SPOON = "SpoonInMugTask"  # the simulator task nearest to the study's put-spoon-in-mug (E1)
ARMS = ("droid", "polaris", "mix")


class RunError(Exception):
    pass


NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


def episode_files(client_dir):
    """Every static.json two folders below the client folder, hidden folders included."""
    out = []
    for a in sorted(os.listdir(client_dir)):
        pa_ = os.path.join(client_dir, a)
        if not os.path.isdir(pa_):
            continue
        for b in sorted(os.listdir(pa_)):
            p = os.path.join(pa_, b, "static.json")
            if os.path.isfile(p):
                out.append(p)
    return out


def load_run(root, name, tasks=TASKS, clients=CLIENTS):
    """Successes per task (0..clients) of one run, and the file identities (device, inode) of its episode records.
    Every client must hold each task exactly once."""
    if not NAME_RE.match(name or ""):
        raise RunError(f"{name!r} is not a run name")
    out = {t: 0 for t in tasks}
    files = []
    for k in range(1, clients + 1):
        cdir = os.path.join(root, f"{name}-{k}")
        if not os.path.isdir(cdir):
            raise RunError(f"{name}, client {k}: no folder")
        seen = {}
        for p in episode_files(cdir):
            try:
                d = json.load(open(p), object_pairs_hook=pa.no_duplicate_keys)
            except (pa.TableError, ValueError) as e:
                raise RunError(f"{name}, client {k}: a record cannot be read ({e})")
            t, s = d.get("eval.task"), d.get("eval.success")
            if t not in out:
                raise RunError(f"{name}, client {k}: an episode of a task that is not in the list")
            if t in seen:
                raise RunError(f"{name}, client {k}: task {t} has two episodes")
            if s is not True and s is not False:
                raise RunError(f"{name}, client {k}: task {t} has no success mark")
            seen[t] = s
            st = os.stat(p)
            files.append((st.st_dev, st.st_ino))
        if len(seen) != len(tasks):
            raise RunError(f"{name}, client {k}: {len(seen)} of {len(tasks)} tasks have an episode")
        for t, s in seen.items():
            out[t] += int(s)
    return out, files


END_RE = re.compile(r"^QRUN end (\S+) .* VERDICT (counts|failed)$")


def runs_of_queue(log_path):
    """{arm: the name of the try that counts, or None}, from the log of sim3_q.sh. The queue must have ended."""
    lines = [ln.replace("\r", "") for ln in open(log_path, encoding="utf-8", newline="").read().split("\n")]
    if not any(ln.startswith("sim3 queue ENDED ") for ln in lines):
        raise RunError("the queue has not ended")
    verdicts = {}
    for ln in lines:
        m = END_RE.match(ln)
        if m:
            if m.group(1) in verdicts:
                raise RunError(f"the queue's log has two end lines for {m.group(1)}")
            verdicts[m.group(1)] = m.group(2)
    known = {f"rl-sim3-{a}{suffix}" for a in ARMS for suffix in ("", "-b")}
    if set(verdicts) - known:
        raise RunError("the queue's log names a try that the queue script does not make")
    out = {}
    for a in ARMS:
        first, second = verdicts.get(f"rl-sim3-{a}"), verdicts.get(f"rl-sim3-{a}-b")
        # the first try that counts is the arm's run, also if the log holds a second try
        out[a] = f"rl-sim3-{a}" if first == "counts" else f"rl-sim3-{a}-b" if second == "counts" else None
    return out


def boot_ci_tasks(ds, seed=pa.SEED, b=pa.B_BOOT):
    """Percentile interval of the mean difference, resampling the tasks."""
    rng = random.Random(seed)
    n = len(ds)
    means = sorted(sum(ds[rng.randrange(n)] for _ in range(n)) / n for _ in range(b))
    return pa.percentile(means, 0.025), pa.percentile(means, 0.975)


def describe(runs, a, b, tasks=TASKS):
    """The descriptive numbers of a pair: no count of tasks ahead or behind, no share, no p-value."""
    if runs.get(a) is None or runs.get(b) is None:
        return {"a": a, "b": b, "estimable": False}
    ds = [runs[a][t] - runs[b][t] for t in tasks]
    return {"a": a, "b": b, "estimable": True, "tasks": len(ds), "total_diff": sum(ds),
            "mean_diff": sum(ds) / len(ds), "boot": boot_ci_tasks(ds)}


def compare(runs, a, b, tasks=TASKS):
    """The descriptive numbers and the exact sign test over the tasks whose difference is not zero."""
    res = describe(runs, a, b, tasks)
    if not res["estimable"]:
        return res
    ds = [runs[a][t] - runs[b][t] for t in tasks]
    pos, neg = sum(d > 0 for d in ds), sum(d < 0 for d in ds)
    res.update(pos=pos, neg=neg, ties=len(ds) - pos - neg,
               share=pos / (pos + neg) if pos + neg else float("nan"),
               share_ci=pa.clopper_pearson(pos, pos + neg), p=pa.exact_sign_test(pos, neg))
    res["rejected"] = res["p"] < pa.ALPHA
    res["direction"] = "ahead" if pos > neg else "behind" if neg > pos else "even"
    return res


def order_text(totals):
    """The arms from the lowest total to the highest, with = between equal totals."""
    arms = sorted(totals, key=lambda a: (totals[a], ARMS.index(a)))
    out = arms[0]
    for prev, a in zip(arms, arms[1:]):
        out += (" = " if totals[a] == totals[prev] else " < ") + a
    return out


def compute(runs, tasks=TASKS, clients=CLIENTS):
    """runs: {arm: successes per task, or None if the arm has no run that counts}."""
    n = len(tasks) * clients
    h1 = compare(runs, "mix", "droid", tasks)
    gate = h1["estimable"] and h1["rejected"]  # Hs2 is open only if Hs1 is rejected
    h2 = compare(runs, "mix", "polaris", tasks) if gate else describe(runs, "mix", "polaris", tasks)
    h2_tested = gate and h2["estimable"]
    s1 = compare(runs, "polaris", "droid", tasks)
    have = [a for a in ARMS if runs.get(a) is not None]
    totals = {a: sum(runs[a].values()) for a in have}
    full = len(have) == len(ARMS)
    strict = full and len(set(totals.values())) == len(ARMS)
    return {"episodes": n, "totals": totals, "h1": h1, "h2": h2, "h2_gate": gate, "h2_tested": h2_tested, "s1": s1,
            "order": order_text(totals) if full else None,
            "matches_registered_order": strict and tuple(sorted(ARMS, key=lambda a: totals[a])) == pa.SIM_ORDER,
            "spoon": {a: runs[a][SPOON] if SPOON in runs[a] else None for a in have},
            "per_task": {t: {a: runs[a][t] for a in have} for t in tasks}}


def show(res, label, n, tested=True):
    a, b = res["a"], res["b"]
    head = f"  {label} {a} vs {b}"
    if not res["estimable"]:
        print(f"{head}: not estimable, an arm has no run that counts")
        return
    desc = (f"difference of the totals {res['total_diff']:+d} of {n} episodes, mean per task {res['mean_diff']:+.2f} "
            f"of 6 [{res['boot'][0]:+.2f}, {res['boot'][1]:+.2f}] (bootstrap over tasks, descriptive)")
    if not tested:
        print(f"{head} (not tested): {desc}")
        return
    print(f"{head}: tasks {res['tasks']}, {a} ahead in {res['pos']}, behind in {res['neg']}, equal in "
          f"{res['ties']}, exact p {pa.fmt_p(res['p'])}")
    if res["pos"] + res["neg"]:
        print(f"    share of the unequal tasks won by {a} {res['share']:.4f} "
              f"[{res['share_ci'][0]:.4f}, {res['share_ci'][1]:.4f}] (exact)")
    else:
        print("    no unequal tasks: the share of unequal tasks is not defined")
    print(f"    {desc}")


def verdict(res):
    return ("REJECTED, " + res["a"] + " " + res["direction"]) if res["rejected"] else "not rejected"


def render(res, names):
    n = res["episodes"]
    print("THE THREE CHECKPOINTS IN THE SIMULATOR, ONE NEW RUN EACH (not registered; Deviations)")
    for a in ARMS:
        if a in res["totals"]:
            print(f"  {a:<8} run {names[a]}: {res['totals'][a]}/{n} ({res['totals'][a] / n * 100:.1f}%)")
        else:
            print(f"  {a:<8} no run that counts")
    print("\nfixed sequence over tasks (mix vs polaris is tested only if mix vs droid is rejected)")
    show(res["h1"], "Hs1", n)
    if res["h1"]["estimable"]:
        print(f"  Hs1 {verdict(res['h1'])} at {pa.ALPHA}")
    if res["h2_gate"]:
        show(res["h2"], "Hs2", n)
        if res["h2_tested"]:
            print(f"  Hs2 {verdict(res['h2'])} at {pa.ALPHA}")
    else:
        print("  Hs2 not tested")
        show(res["h2"], "mix-polaris", n, tested=False)
    print("\nsecondary, without correction")
    show(res["s1"], "Ss1", n)
    if res["order"] is None:
        print("\norder of the totals: not given, an arm has no run that counts")
    else:
        print(f"\norder of the totals: {res['order']}; " + ("this is the order of section 1" if
              res["matches_registered_order"] else "this is not the order of section 1 (droid < polaris < mix)"))
    print(f"{SPOON}, successes of 6: " + ", ".join(f"{a} {res['spoon'][a]}" for a in ARMS if a in res["spoon"]))
    have = [a for a in ARMS if a in res["totals"]]
    print(f"\nsuccesses of 6 by task ({', '.join(have)})")
    for t, c in res["per_task"].items():
        print(f"  {t:<34} " + " ".join(str(c[a]) for a in have))


def cmd_report(args):
    names = runs_of_queue(args.queue_log)
    runs, files = {}, []
    for a in ARMS:
        if names[a] is None:
            runs[a] = None
            continue
        runs[a], fs = load_run(args.root, names[a])
        files += fs
    if len(set(files)) != len(files):
        raise RunError("two episode records are the same file")
    if all(r is None for r in runs.values()):
        raise RunError("no arm has a run")
    res = compute(runs)
    body = io.StringIO()
    with contextlib.redirect_stdout(body):
        render(res, {a: names[a] or "none" for a in ARMS})
    print(body.getvalue(), end="")
    return res


def selftest(args=None):
    tasks = ("A", "B", "C", "D", "E", "F", "G", "H")
    runs = {"droid": dict(zip(tasks, (0, 1, 2, 3, 0, 1, 2, 3))),
            "polaris": dict(zip(tasks, (1, 1, 3, 3, 1, 1, 3, 3))),
            "mix": dict(zip(tasks, (2, 2, 4, 5, 6, 3, 3, 4)))}
    r = compare(runs, "mix", "droid", tasks)
    assert (r["pos"], r["neg"], r["ties"], r["total_diff"]) == (8, 0, 0, 17) and r["rejected"] and r["direction"] == "ahead"
    assert abs(r["p"] - 2 / 256) < 1e-12 and abs(r["mean_diff"] - 17 / 8) < 1e-12
    assert r["boot"][0] <= r["mean_diff"] <= r["boot"][1] and r["boot"] == compare(runs, "mix", "droid", tasks)["boot"]
    r = compare(runs, "polaris", "droid", tasks)
    assert (r["pos"], r["neg"], r["ties"], r["total_diff"]) == (4, 0, 4, 4) and not r["rejected"]  # p = 2/16
    assert abs(r["p"] - 0.125) < 1e-12
    r = compare(runs, "droid", "mix", tasks)
    assert (r["pos"], r["neg"]) == (0, 8) and r["direction"] == "behind" and r["total_diff"] == -17
    same = compare({"a": runs["mix"], "b": runs["mix"]}, "a", "b", tasks)
    assert same["p"] == 1.0 and same["ties"] == 8 and same["share"] != same["share"] and same["boot"] == (0.0, 0.0)
    # more tasks won, fewer successes in total: the test follows the tasks, the totals are reported beside it
    odd = {"a": dict(zip(tasks, (1, 1, 1, 1, 1, 1, 1, 0))), "b": dict(zip(tasks, (0, 0, 0, 0, 0, 0, 0, 6)))}
    r = compare(odd, "a", "b", tasks)
    assert (r["pos"], r["neg"], r["total_diff"], r["direction"]) == (7, 1, 1, "ahead")
    odd["b"]["H"] = 6; odd["a"]["A"] = 0
    r = compare(odd, "a", "b", tasks)
    assert (r["pos"], r["neg"], r["total_diff"], r["direction"]) == (6, 1, 0, "ahead")
    d = describe(runs, "mix", "polaris", tasks)
    assert set(d) == {"a", "b", "estimable", "tasks", "total_diff", "mean_diff", "boot"} and d["total_diff"] == 13
    assert order_text({"droid": 44, "polaris": 44, "mix": 74}) == "droid = polaris < mix"
    assert order_text({"droid": 5, "polaris": 5, "mix": 5}) == "droid = polaris = mix"
    assert order_text({"droid": 9, "polaris": 5, "mix": 5}) == "polaris = mix < droid"
    assert order_text({"droid": 1, "polaris": 2, "mix": 3}) == "droid < polaris < mix"

    res = compute(runs, tasks, 6)
    assert res["totals"] == {"droid": 12, "polaris": 16, "mix": 29} and res["episodes"] == 48
    assert res["order"] == "droid < polaris < mix" and res["matches_registered_order"] and res["h2_tested"]
    assert "p" in res["h2"] and res["h2"]["rejected"]
    tie = compute(dict(runs, polaris=runs["droid"]), tasks, 6)
    assert tie["order"] == "droid = polaris < mix" and not tie["matches_registered_order"]
    # Hs1 not rejected: nothing of a test is computed for mix against polaris, whatever its data
    flat = compute(dict(runs, mix=dict(zip(tasks, (1, 0, 3, 2, 1, 0, 3, 2))), polaris=dict.fromkeys(tasks, 6)), tasks, 6)
    assert not flat["h2_tested"] and flat["h1"]["pos"] == flat["h1"]["neg"] == 4
    assert not ({"p", "pos", "neg", "share", "share_ci", "rejected", "direction", "ties"} & set(flat["h2"]))
    assert flat["h2"]["estimable"] and flat["h2"]["total_diff"] == 12 - 48
    # an arm without a run: its comparisons are not estimable; Hs2 is not tested without Hs1
    for gone, est in (("droid", (False, True, False)), ("mix", (False, False, True)), ("polaris", (True, False, False))):
        m = compute(dict(runs, **{gone: None}), tasks, 6)
        assert (m["h1"]["estimable"], m["h2"]["estimable"], m["s1"]["estimable"]) == est, gone
        assert m["order"] is None and not m["matches_registered_order"] and gone not in m["totals"]
        assert m["h2_gate"] == (gone == "polaris") and not m["h2_tested"] and "p" not in m["h2"]
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            render(m, {"droid": "d", "polaris": "p", "mix": "m", gone: "none"})
        t = out.getvalue()
        assert "no run that counts" in t and "not estimable" in t and "order of the totals: not given" in t
        assert ("Hs2 not tested" in t) == (gone != "polaris")
        assert t.count("exact p") == (1 if gone != "droid" else 0)

    rng = random.Random(3)
    with tempfile.TemporaryDirectory() as tmp:
        truth = {}
        roots = iter(range(10 ** 6))

        def write(root, name, rate, skip=None, twice=None, extra=None, nomark=None, dupkey=None, hidden=None):
            truth[name] = {t: 0 for t in TASKS}
            for k in range(1, CLIENTS + 1):
                order = list(TASKS)
                rng.shuffle(order)
                if k == 2 and twice:
                    order.append(twice)
                if k == 2 and extra:
                    order.append(extra)
                for i, t in enumerate(order):
                    if k == 3 and t == skip:
                        continue
                    top = ".batch" if (k == 5 and t == hidden) else "000000000000"
                    d = os.path.join(root, f"{name}-{k}", top, f"{i:012d}")
                    os.makedirs(d)
                    s = rng.random() < rate(t)
                    if t in truth[name]:
                        truth[name][t] += int(s)
                    rec = {"eval.task": t, "eval.success": s, "other": 1}
                    if k == 4 and t == nomark:
                        del rec["eval.success"]
                    text = json.dumps(rec)
                    if k == 6 and t == dupkey:
                        text = text[:-1] + ', "eval.success": true}'
                    open(os.path.join(d, "static.json"), "w").write(text)
                os.makedirs(os.path.join(root, f"{name}-{k}", "telemetry"), exist_ok=True)   # as in a real run
                open(os.path.join(root, f"{name}-{k}", "run_metadata_1.yaml"), "w").write("x: 1\n")

        def end(name, verdict="counts"):
            return (f"QRUN end {name} rc 0 episodes 240 with a success mark 240, 790 min 2026-12-23T00:00:00Z; "
                    f"COMPLETE; server tracebacks 0 VERDICT {verdict}")

        def case(spec, log=None, ended=True, after=None):
            """spec: {run name: rate, or (rate, keyword arguments of write)}. Returns (result, text, root)."""
            root = os.path.join(tmp, f"case{next(roots)}")
            os.makedirs(root)
            for name, v in spec.items():
                rate, kw = v if isinstance(v, tuple) else (v, {})
                write(root, name, rate, **kw)
            lines = ["sim3 queue start 2026-12-22T12:00:00Z"]
            lines += log if log is not None else [end(n) for n in spec]
            if ended:
                lines.append("sim3 queue ENDED 2026-12-24T04:00:00Z")
            open(os.path.join(root, "q.out"), "w").write("\n".join(lines) + "\n")
            if after:
                after(root)
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                res = cmd_report(argparse.Namespace(root=root, queue_log=os.path.join(root, "q.out")))
            return res, out.getvalue(), root

        def refused(*a, **k):
            try:
                case(*a, **k)
            except RunError:
                return True
            return False

        D, P, M = "rl-sim3-droid", "rl-sim3-polaris", "rl-sim3-mix"
        low, mid = (lambda t: 0.1), (lambda t: 0.3)
        high = lambda t: 0.9 if t != SPOON else 0.0
        res, text, root = case({D: low, P: mid, M: (high, {"hidden": TASKS[11]})})   # one episode in a hidden folder
        got, files = load_run(root, M)
        assert got == truth[M] and got[SPOON] == 0 and set(got) == set(TASKS) and len(TASKS) == 40 and len(files) == 240
        assert res["episodes"] == 240 and res["totals"] == {"droid": sum(truth[D].values()),
                                                            "polaris": sum(truth[P].values()), "mix": sum(truth[M].values())}
        assert res["h1"]["rejected"] and res["h2_tested"] and res["matches_registered_order"]
        assert res["h1"]["pos"] == sum(truth[M][t] > truth[D][t] for t in TASKS)
        assert res["h1"]["neg"] == sum(truth[M][t] < truth[D][t] for t in TASKS)
        assert res["h1"]["total_diff"] == res["totals"]["mix"] - res["totals"]["droid"]
        assert res["spoon"] == {"droid": truth[D][SPOON], "polaris": truth[P][SPOON], "mix": 0}
        assert "Hs1 REJECTED, mix ahead" in text and "Hs2 REJECTED" in text and "not registered" in text
        assert text.count("exact p") == 3 and text.count("share of the unequal tasks") == 3
        assert all(f"  {t:<34} {truth[D][t]} {truth[P][t]} {truth[M][t]}" in text for t in TASKS)
        assert f"{SPOON}, successes of 6: droid {truth[D][SPOON]}, polaris {truth[P][SPOON]}, mix 0" in text
        assert f"run {M}:" in text
        if getattr(args, "show", False):
            print(text)
        # mix and droid with the same successes in every task: Hs1 is not rejected, so Hs2 is not tested
        fixed = lambda t: 1.0 if TASKS.index(t) % 4 == 0 else 0.0
        res2, t2, _ = case({D: fixed, P: mid, M: fixed})
        assert not res2["h1"]["rejected"] and not res2["h2_tested"] and not res2["h2_gate"] and res2["h1"]["ties"] == 40
        assert res2["totals"]["mix"] == res2["totals"]["droid"] == 60
        assert "no unequal tasks: the share of unequal tasks is not defined" in t2
        assert "Hs2 not tested" in t2 and "mix-polaris mix vs polaris (not tested)" in t2
        assert "exact p" not in t2.split("Hs2 not tested")[1].split("secondary")[0] and t2.count("exact p") == 2
        assert ("order of the totals: droid = mix < polaris" in t2) == (res2["totals"]["polaris"] > 60)
        if getattr(args, "show", False):
            print(t2)
        # the second try is the run when the first did not count; the first try's episodes are not read
        res3, t3, _ = case({D: low, D + "-b": mid, P: mid, M: high},
                           log=[end(D, "failed"), end(D + "-b"), end(P), end(M)])
        assert res3["totals"]["droid"] == sum(truth[D + "-b"].values()) and f"run {D}-b:" in t3
        # an arm whose two tries failed has no run; so has an arm whose first try was cut short and whose second failed
        res4, t4, _ = case({D: low, P: mid, P + "-b": mid, M: high},
                           log=[end(D), end(P, "failed"), end(P + "-b", "failed"), "NORUN polaris", end(M)])
        assert "polaris" not in res4["totals"] and res4["h1"]["estimable"] and not res4["s1"]["estimable"]
        assert res4["h2_gate"] and not res4["h2_tested"] and "polaris  no run that counts" in t4
        res5, t5, _ = case({D: low, P: mid, M: high, M + "-b": high},
                           log=[end(D), end(P), f"QRUN start {M} (mix, sha256:x) t", end(M + "-b", "failed"), "NORUN mix"])
        assert "mix" not in res5["totals"] and res5["s1"]["estimable"] and not res5["h1"]["estimable"]

        ok = {D: low, P: mid, M: high}
        assert not refused(ok)
        assert refused(ok, ended=False)                                                     # the queue has not ended
        assert refused(ok, log=[end(D), end(D), end(P), end(M)])                            # two end lines for a try
        assert refused(ok, log=[end(D), end(P), end(M), end("rl-sim3-other")])              # a try the queue does not make
        res6, t6, _ = case({D: low, D + "-b": mid, P: mid, M: high}, log=[end(D), end(D + "-b"), end(P), end(M)])
        assert res6["totals"]["droid"] == sum(truth[D].values()) and f"run {D}:" in t6   # the first try that counts
        assert refused({}, log=[])                                                          # no arm has a run
        assert refused({D: low, P: mid}, log=[end(D), end(P), end(M)])                      # a counted run without folders
        assert refused({D: low, P: mid, M: (high, {"skip": TASKS[5]})})
        assert refused({D: (low, {"twice": TASKS[7]}), P: mid, M: high})
        assert refused({D: low, P: (mid, {"extra": "SomeOtherTask"}), M: high})
        assert refused({D: low, P: mid, M: (high, {"nomark": TASKS[9]})})
        assert refused({D: low, P: mid, M: (high, {"dupkey": TASKS[13]})})

        def hidden_twice(root):                                # a second episode of a task in a hidden folder
            os.makedirs(os.path.join(root, f"{M}-1", ".x", "y"))
            json.dump({"eval.task": TASKS[0], "eval.success": True},
                      open(os.path.join(root, f"{M}-1", ".x", "y", "static.json"), "w"))
        assert refused(ok, after=hidden_twice)

        def linked_clients(root):                              # the clients of mix are links to the clients of droid
            import shutil
            for k in range(1, CLIENTS + 1):
                shutil.rmtree(os.path.join(root, f"{M}-{k}"))
                os.symlink(os.path.join(root, f"{D}-{k}"), os.path.join(root, f"{M}-{k}"))
        assert refused(ok, after=linked_clients)

        def linked_batches(root):                              # the batch folders of mix are links to those of droid
            import shutil
            for k in range(1, CLIENTS + 1):
                shutil.rmtree(os.path.join(root, f"{M}-{k}", "000000000000"))
                os.symlink(os.path.join(root, f"{D}-{k}", "000000000000"), os.path.join(root, f"{M}-{k}", "000000000000"))
        assert refused(ok, after=linked_batches)

        def one_client_six_times(root):                        # six clients of polaris that are one folder
            import shutil
            for k in range(2, CLIENTS + 1):
                shutil.rmtree(os.path.join(root, f"{P}-{k}"))
                os.symlink(os.path.join(root, f"{P}-1"), os.path.join(root, f"{P}-{k}"))
        assert refused(ok, after=one_client_six_times)
        for bad in ("./d", "d/../m", "m*", "", ".d"):
            try:
                load_run(tmp, bad)
                raise AssertionError(bad)
            except RunError:
                pass
        assert runs_of_queue(os.path.join(root, "q.out")) == {"droid": D, "polaris": P, "mix": M}

        def hard_links(root):                                  # the records of mix are hard links to those of droid
            for k in range(1, CLIENTS + 1):
                src = {json.load(open(p))["eval.task"]: p for p in episode_files(os.path.join(root, f"{D}-{k}"))}
                for p in episode_files(os.path.join(root, f"{M}-{k}")):
                    t = json.load(open(p))["eval.task"]
                    os.remove(p)
                    os.link(src[t], p)
        assert refused(ok, after=hard_links)
        cr = os.path.join(root, "q-cr.out")                    # a carriage return inside an end line
        open(cr, "w", newline="").write("sim3 queue start x\n" + end(D).replace("COMPLETE;", "COMPLETE\r;") + "\n"
                                        + end(P) + "\n" + end(M) + "\nsim3 queue ENDED x\n")
        assert runs_of_queue(cr) == {"droid": D, "polaris": P, "mix": M}
    print("selftest ok")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("report")
    p.add_argument("--root", required=True)
    p.add_argument("--queue-log", required=True)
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
