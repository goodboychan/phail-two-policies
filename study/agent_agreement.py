#!/usr/bin/env python3
"""Agreement of the language-model graders with the human grader on the step score.

Not a registered analysis. It computes the numbers named in the Deviations entry of 22 December 2026 of
PREREGISTRATION.md ("language models also grade the steps"). Everything it prints is exploratory.

It runs after `blind_coding.py merge`, on the merged episode table, and uses the loaders and checks of the
registered `prereg_analysis.py` (which must sit in the same folder): the plan against its hash, the assignment
against its commitment, the table against the table of outcomes that was frozen before grading, the human
grader's score sheets against the table and the keys, and both gradings complete.

    agent_agreement.py report --table T --plan1 P --plan1-sha256 H --map M [--salt S]
        --outcomes FROZEN_TABLE --outcomes-sha256 H
        --sheet S1 --key K1 --key-sha256 H --resheet S2 --rekey K2 --rekey-sha256 H
        --model NAME=FIRST_SHEET,SECOND_SHEET [--model ...] [--apart NAME=FIRST_SHEET,SECOND_SHEET ...]
    agent_agreement.py selftest

A model's score sheet holds the rows of the blank score sheet of its grading (codes, order, tasks), with a step
from 0 to 4, or no step where the model gave no answer that counts. Its grades are placed by the key of that
grading, as the human grader's are. A model given with --apart is reported under its own heading.

For each model it prints:
  - how many episodes it graded;
  - against the human grader's first grades, over the episodes both graded: the share of equal grades, Cohen's
    kappa with quadratic weights (and with linear weights, the weights of the registered repeatability check),
    and the table of grades against grades;
  - the same, with its table, between the model's two gradings of the re-graded episodes, beside the human
    grader's two gradings;
  - how often a grade of 4 and the platform's verdict of success go together;
  - the step-score part of the comparisons for which the registered analysis prints a step score (mix vs droid;
    mix vs polaris only if the registered test of H1 rejects; polaris vs droid), computed by the registered
    `compare` with the model's grades in place of the human grader's. These are descriptions, not tests.
"""
import argparse
import contextlib
import csv
import hashlib
import io
import json
import os
import random
import sys
import tempfile
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import prereg_analysis as pa  # noqa: E402

K = 5  # grades 0..4


def kappa_quadratic(a, b, k=K):
    """Cohen's kappa with quadratic weights for two gradings on 0..k-1."""
    n = len(a)
    if n == 0:
        return float("nan")
    w = lambda i, j: 1 - ((i - j) / (k - 1)) ** 2
    po = sum(w(x, y) for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(w(i, j) * ca[i] * cb[j] for i in range(k) for j in range(k)) / n ** 2
    return float("nan") if pe == 1 else (po - pe) / (1 - pe)


def agreement(a, b):
    return {"n": len(a), "equal": sum(x == y for x, y in zip(a, b)),
            "kappa_quadratic": kappa_quadratic(a, b), "kappa_linear": pa.weighted_kappa(a, b),
            "table": [[sum(1 for x, y in zip(a, b) if x == i and y == j) for j in range(K)] for i in range(K)]}


def four_vs_success(pairs):
    """pairs: (grade, success). Counts of grade 4 with success, grade 4 without, success without grade 4, neither."""
    c = Counter((g == 4, s == 1) for g, s in pairs)
    return {"n": len(pairs), "both": c[(True, True)], "four_only": c[(True, False)],
            "success_only": c[(False, True)], "neither": c[(False, False)]}


def slot(r):
    return (r["task"], int(r["block"]), int(r["slot"]))


def model_grades(sheet, key):
    """The grades of a model's score sheet, by episode. The sheet must hold the key's codes, order and tasks row
    by row; a step is 0 to 4 or blank."""
    keys = pa.read_table(key, pa.KEY_COLS)
    rows = pa.read_table(sheet, pa.SHEET_COLS)
    issued = sorted(((k["code"], k["order"], k["task"]) for k in keys), key=lambda x: int(x[1]))
    if [(r["code"], r["order"], r["task"]) for r in rows] != issued:
        raise pa.TableError(f"{sheet}: its codes, order or tasks are not those of the key, row by row")
    at = {k["code"]: slot(k) for k in keys}
    if len(set(at.values())) != len(keys):
        raise pa.TableError(f"{key}: the key names an episode twice")
    out = {}
    for r in rows:
        v = (r["step"] or "").strip()
        if v not in ("", "0", "1", "2", "3", "4"):
            raise pa.TableError(f"{sheet}: a step is not blank or a number from 0 to 4")
        out[at[r["code"]]] = int(v) if v else None
    return out


def step_part(rows, a, b):
    res = pa.compare(rows, a, b)
    if "step_pairs" not in res:
        return None
    return {"pairs": res["step_pairs"], "diff": res["step_diff"], "boot": res["step_boot"], "p": res["step_p"]}


def compute(rows, models):
    """rows: the loaded rows of round 1 with the human grader's grades. models: [(name, first, second, apart)],
    first and second being {episode: grade or None}."""
    coded = [r for r in pa.judged(rows) if r["video"]]
    two = [r for r in coded if r["step2"] is not None]
    h1 = pa.compare(rows, "mix", "droid")
    cmp_pairs = [("mix", "droid")] + ([("mix", "polaris")] if h1["rejected"] else []) + [("polaris", "droid")]
    out = {"coded": len(coded), "second": len(two), "pairs": cmp_pairs,
           "human": {"retest": agreement([r["step"] for r in two], [r["step2"] for r in two]),
                     "four": four_vs_success([(r["step"], r["success"]) for r in coded]),
                     "steps": {p: step_part(rows, *p) for p in cmp_pairs}},
           "models": []}
    for name, first, second, apart in models:
        if set(first) != {slot(r) for r in coded}:
            raise pa.TableError(f"{name}: its first score sheet does not hold exactly the coded episodes")
        if set(second) != {slot(r) for r in two}:
            raise pa.TableError(f"{name}: its second score sheet does not hold exactly the re-graded episodes")
        both = [r for r in coded if first[slot(r)] is not None]
        again = [r for r in two if first[slot(r)] is not None and second[slot(r)] is not None]
        mrows = [dict(r, step=first.get(slot(r)) if r["video"] and r["judged"] else None) for r in rows]
        out["models"].append({
            "name": name, "apart": apart, "graded": len(both),
            "graded_second": sum(1 for r in two if second[slot(r)] is not None),
            "vs_human": agreement([r["step"] for r in both], [first[slot(r)] for r in both]),
            "retest": agreement([first[slot(r)] for r in again], [second[slot(r)] for r in again]),
            "four": four_vs_success([(first[slot(r)], r["success"]) for r in both]),
            "steps": {p: step_part(mrows, *p) for p in cmp_pairs}})
    return out


def fk(x):
    return "not defined" if x != x else f"{x:.2f}"


def line_agree(a):
    if a["n"] == 0:
        return "no episodes"
    return (f"{a['n']} episodes, equal grades {a['equal']}/{a['n']} ({a['equal'] / a['n'] * 100:.0f}%), kappa with "
            f"quadratic weights {fk(a['kappa_quadratic'])}, with linear weights {fk(a['kappa_linear'])}")


def line_four(f):
    return (f"{f['n']} episodes: grade 4 and success {f['both']}, grade 4 without success {f['four_only']}, "
            f"success without grade 4 {f['success_only']}, neither {f['neither']}; they disagree in "
            f"{f['four_only'] + f['success_only']}")


def line_step(s):
    if s is None:
        return "no pairs"
    return (f"pairs {s['pairs']}, mean difference {s['diff']:+.2f} [{s['boot'][0]:+.2f}, {s['boot'][1]:+.2f}], "
            f"exact sign-flip p {pa.fmt_p(s['p'])}")


def print_table(a, rows, cols):
    print(f"  grades against grades (rows: {rows} 0 to 4; columns: {cols} 0 to 4)")
    for i, row in enumerate(a["table"]):
        print(f"    {i} | " + " ".join(f"{c:3d}" for c in row))


def render(res):
    print("STEP GRADING BY LANGUAGE MODELS (not registered; exploratory; Deviations entry of 22 December 2026)")
    print(f"coded episodes {res['coded']}, graded twice by the human grader {res['second']}")
    print("\nhuman grader")
    print(f"  two gradings: {line_agree(res['human']['retest'])}")
    print_table(res["human"]["retest"], "first grading", "second grading")
    print(f"  grade 4 vs the platform's verdict: {line_four(res['human']['four'])}")
    for p in res["pairs"]:
        print(f"  step score, {p[0]} vs {p[1]} (as in the registered analysis): {line_step(res['human']['steps'][p])}")
    for apart in (False, True):
        for m in (m for m in res["models"] if m["apart"] == apart):
            print(f"\n{m['name']}" + (" (reported apart from the other models)" if apart else ""))
            print(f"  graded {m['graded']} of {res['coded']} coded episodes, and {m['graded_second']} of "
                  f"{res['second']} in the second grading")
            print(f"  against the human grader's first grades: {line_agree(m['vs_human'])}")
            print_table(m["vs_human"], "human grader", "model")
            print(f"  two gradings of the model: {line_agree(m['retest'])}")
            print_table(m["retest"], "model's first grading", "model's second grading")
            print(f"  two gradings of the human grader, for comparison (table above): "
                  f"{line_agree(res['human']['retest'])}")
            print(f"  grade 4 vs the platform's verdict: {line_four(m['four'])}")
            for p in res["pairs"]:
                print(f"  step score with the model's grades, {p[0]} vs {p[1]} (a description, not a test): "
                      f"{line_step(m['steps'][p])}")


def parse_model(text):
    name, _, paths = text.partition("=")
    first, _, second = paths.partition(",")
    if not (name and first and second):
        raise pa.TableError("a model is given as NAME=FIRST_SHEET,SECOND_SHEET")
    return name, first, second


def cmd_report(args, commitment=None):
    sha1 = pa.check_plan_hash(args.plan1, args.plan1_sha256, "--plan1-sha256")
    planned = pa.plan_rows(args.plan1, 1)
    m = pa.load_map(args.map, args.salt, commitment or pa.MAP_COMMITMENT, planned)
    frozen = pa.check_outcomes(args.table, args.outcomes, args.outcomes_sha256)
    k1 = pa.check_grades(args.table, "step", args.sheet, args.key, args.key_sha256)
    k2 = pa.check_grades(args.table, "step2", args.resheet, args.rekey, args.rekey_sha256)
    rows = pa.load_round(args.table, args.plan1, 1, m)
    pa.validate_grading(rows)
    models, head = [], [f"plan of round 1: canonical sha256 {sha1}",
                        f"table of outcomes frozen before grading: sha256 {frozen}; the table adds only the grades",
                        f"keys: sha256 {k1} and {k2}",
                        f"human grader's score sheets: sha256 {pa.sha256_file(args.sheet)} and "
                        f"{pa.sha256_file(args.resheet)}"]
    names = set()
    for text, apart in [(t, False) for t in args.model or []] + [(t, True) for t in args.apart or []]:
        name, first, second = parse_model(text)
        if name in names:
            raise pa.TableError(f"model {name} is given twice")
        names.add(name)
        models.append((name, model_grades(first, args.key), model_grades(second, args.rekey), apart))
        head.append(f"{name}: score sheets sha256 {pa.sha256_file(first)} and {pa.sha256_file(second)}")
    if not models:
        raise pa.TableError("no model was given")
    res = compute(rows, models)
    body = io.StringIO()
    with contextlib.redirect_stdout(body):
        render(res)
    print("\n".join(head) + "\n")
    print(body.getvalue(), end="")
    return res


def selftest(args=None):
    assert abs(kappa_quadratic([0, 1, 2, 3, 4], [0, 1, 2, 3, 4]) - 1) < 1e-12
    assert abs(kappa_quadratic([0, 0, 4, 4], [0, 4, 4, 4]) - 0.5) < 1e-12       # po 3/4, pe 1/2
    assert abs(kappa_quadratic([0, 2, 4], [2, 2, 4]) - 2 / 3) < 1e-12           # po 11/12, pe 3/4
    assert abs(pa.weighted_kappa([0, 2, 4], [2, 2, 4]) - 4 / 7) < 1e-12         # linear: po 5/6, pe 11/18
    assert kappa_quadratic([3, 3], [3, 3]) != kappa_quadratic([3, 3], [3, 3])   # one grade only: not defined
    a = agreement([0, 4, 4, 2], [0, 4, 3, 2])
    assert (a["n"], a["equal"], a["table"][4][3], a["table"][4][4], sum(map(sum, a["table"]))) == (4, 3, 1, 1, 4)
    f = four_vs_success([(4, 1), (4, 0), (3, 1), (0, 0), (4, 1)])
    assert (f["both"], f["four_only"], f["success_only"], f["neither"]) == (2, 1, 1, 1)

    rng = random.Random(7)
    with tempfile.TemporaryDirectory() as tmp:
        P = lambda n: os.path.join(tmp, n)
        plan = pa.synthetic_plan(1, rng)
        json.dump(plan, open(P("plan.json"), "w"))
        planned = pa.plan_rows(P("plan.json"), 1)
        m = {}
        for t in pa.TASKS:
            for b in range(1, pa.ROUND_SHAPE[1][0] + 1):
                names = [n for _, tt, bb, _, n in planned if (tt, bb) == (t, b)]
                for n, arm in zip(names, rng.sample(pa.ARMS, 3)):
                    m[n] = arm
        salt = "ab" * 32
        order = [n for *_, n in sorted(planned, key=lambda r: (pa.TASKS.index(r[1]), r[2], r[4]))]
        c0 = pa.map_commitment(m, salt, order)
        json.dump(m, open(P("map.json"), "w"))

        def build(rate):
            rows = []
            for rnd, t, b, s, n in planned:
                ok = int(rng.random() < rate[m[n]])
                step = 4 if ok else rng.choice([0, 1, 2, 3, 3])
                if len(rows) % 6 == 0:  # the grade and the verdict do not always go together
                    step = 3 if ok else 4
                rows.append({"round": rnd, "task": t, "block": b, "slot": s, "endpoint": n, "judged": 1, "success": ok,
                             "video": 1, "step": step, "step2": "", "time_s": "", "run_index": (b - 1) * 3 + s,
                             "attempts": 1})
            drawn = set(pa.regrade_from([dict(r) for r in rows]))
            for r in rows:
                if slot(r) in drawn:
                    r["step2"] = max(0, r["step"] - (rng.random() < 0.3))
            with open(P("table.csv"), "w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=pa.TABLE_COLS)
                w.writeheader()
                w.writerows(rows)
            with open(P("frozen.csv"), "w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=pa.TABLE_COLS)
                w.writeheader()
                w.writerows(dict(r, step="", step2="") for r in rows)
            for col, tag in (("step", "1"), ("step2", "2")):
                graded = [r for r in rows if str(r[col]) != ""]
                rng.shuffle(graded)
                with open(P(f"sheet{tag}.csv"), "w", newline="") as fs, open(P(f"key{tag}.csv"), "w", newline="") as fk_:
                    ws, wk = csv.DictWriter(fs, fieldnames=pa.SHEET_COLS), csv.DictWriter(fk_, fieldnames=pa.KEY_COLS)
                    ws.writeheader()
                    wk.writeheader()
                    for i, r in enumerate(graded, start=1):
                        code = f"{tag}{i:07x}"
                        ws.writerow({"order": i, "code": code, "task": r["task"], "step": r[col], "note": ""})
                        wk.writerow({"code": code, "order": i, "task": r["task"], "block": r["block"],
                                     "slot": r["slot"], "endpoint": r["endpoint"], "uid": "u", "path": "p"})
            return rows

        def model_sheet(name, tag, fn):
            """A model's sheet for grading `tag`: the human sheet's rows with the step changed by fn(code, step)."""
            rows = pa.read_table(P(f"sheet{tag}.csv"), pa.SHEET_COLS)
            path = P(f"{name}{tag}.csv")
            with open(path, "w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=pa.SHEET_COLS)
                w.writeheader()
                for r in rows:
                    w.writerow(dict(r, step=fn(r["code"], int(r["step"])), note="n"))
            return path

        def run(models, apart=(), **over):
            ns = argparse.Namespace(
                table=P("table.csv"), plan1=P("plan.json"), plan1_sha256=pa.plan_sha256(P("plan.json")),
                map=P("map.json"), salt=salt, outcomes=P("frozen.csv"),
                outcomes_sha256=pa.sha256_file(P("frozen.csv")), sheet=P("sheet1.csv"),
                key=P("key1.csv"), key_sha256=pa.sha256_file(P("key1.csv")), resheet=P("sheet2.csv"),
                rekey=P("key2.csv"), rekey_sha256=pa.sha256_file(P("key2.csv")), model=list(models),
                apart=list(apart))
            for k, v in over.items():
                setattr(ns, k, v)
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                res = cmd_report(ns, commitment=c0)
            return res, out.getvalue()

        # in the first case H1 is rejected; in the second mix and droid never differ, so it is not
        for rate in ({"droid": 0.05, "polaris": 0.5, "mix": 0.95}, {"droid": 1.0, "polaris": 0.5, "mix": 1.0}):
            rows = build(rate)
            same = [model_sheet("same", t, lambda c, s: s) for t in "12"]
            low = [model_sheet("low", "1", lambda c, s: max(0, s - 1)), model_sheet("low", "2", lambda c, s: s)]
            gaps = [model_sheet("gaps", "1", lambda c, s: "" if int(c[1:], 16) % 9 == 0 else s),
                    model_sheet("gaps", "2", lambda c, s: "" if int(c[1:], 16) % 5 == 0 else 4 - s)]
            up = [model_sheet("up", "1", lambda c, s: min(4, s + 1)), model_sheet("up", "2", lambda c, s: s)]
            none = [model_sheet("none", t, lambda c, s: "") for t in "12"]
            res, text = run([f"same={same[0]},{same[1]}", f"low={low[0]},{low[1]}", f"up={up[0]},{up[1]}"],
                            [f"gaps={gaps[0]},{gaps[1]}", f"none={none[0]},{none[1]}"])
            loaded = pa.load_round(P("table.csv"), P("plan.json"), 1, m)
            coded = [r for r in loaded if r["video"]]
            two = [r for r in coded if r["step2"] is not None]
            assert res["coded"] == 90 and res["second"] == 18 and len(two) == 18
            gate = pa.compare(loaded, "mix", "droid")["rejected"]
            assert res["pairs"] == [("mix", "droid")] + ([("mix", "polaris")] if gate else []) + [("polaris", "droid")]
            assert gate == (rate["droid"] < 0.5)  # the two cases cover both forms of the list
            ms = {x["name"]: x for x in res["models"]}
            # a model with the human grader's grades: full agreement, and the human grader's numbers everywhere
            s = ms["same"]
            assert s["graded"] == 90 and s["vs_human"]["equal"] == 90 and abs(s["vs_human"]["kappa_quadratic"] - 1) < 1e-12
            assert s["four"] == res["human"]["four"] and s["steps"] == res["human"]["steps"]
            assert s["retest"] == res["human"]["retest"] and not s["apart"]
            assert res["human"]["retest"]["n"] == 18
            assert res["human"]["retest"]["equal"] == sum(r["step"] == r["step2"] for r in two)
            hf = res["human"]["four"]  # the grade and the verdict differ in some episodes of this table
            assert hf["both"] == sum(r["step"] == 4 and r["success"] == 1 for r in coded)
            assert hf["four_only"] == sum(r["step"] == 4 and r["success"] == 0 for r in coded) > 0
            assert hf["success_only"] == sum(r["step"] != 4 and r["success"] == 1 for r in coded) > 0
            assert hf["both"] + hf["four_only"] + hf["success_only"] + hf["neither"] == 90
            for p in res["pairs"]:  # the human grader's step part is the registered one
                reg = pa.compare(loaded, *p)
                assert res["human"]["steps"][p] == {"pairs": reg["step_pairs"], "diff": reg["step_diff"],
                                                    "boot": reg["step_boot"], "p": reg["step_p"]}
            # a model one step lower (not below 0): equal only where the human grader gave 0; never a 4
            lo = ms["low"]
            zeros = sum(r["step"] == 0 for r in coded)
            assert lo["vs_human"]["equal"] == zeros and lo["four"]["both"] == 0 and lo["four"]["four_only"] == 0
            assert lo["four"]["success_only"] == sum(r["success"] for r in coded)
            # a model one step higher (not above 4): its 4s are the human grader's 3s and 4s, against the verdict
            hi = ms["up"]
            assert hi["four"]["both"] == sum(r["step"] >= 3 and r["success"] == 1 for r in coded) > hf["both"]
            assert hi["four"]["four_only"] == sum(r["step"] >= 3 and r["success"] == 0 for r in coded)
            assert hi["vs_human"]["equal"] == sum(r["step"] == 4 for r in coded)
            assert hi["vs_human"]["table"][3][4] == sum(r["step"] == 3 for r in coded)
            # a model without any answer: nothing to compare, and no failure
            no = ms["none"]
            assert no["graded"] == no["graded_second"] == no["vs_human"]["n"] == no["retest"]["n"] == no["four"]["n"] == 0
            assert all(v is None for v in no["steps"].values()) and no["apart"]
            assert no["vs_human"]["kappa_quadratic"] != no["vs_human"]["kappa_quadratic"]
            assert sum(map(sum, s["retest"]["table"])) == 18 and sum(map(sum, res["human"]["retest"]["table"])) == 18
            assert lo["vs_human"]["table"][4][3] == sum(r["step"] == 4 for r in coded)
            assert sum(map(sum, lo["vs_human"]["table"])) == 90
            a, b = [r["step"] for r in coded], [max(0, r["step"] - 1) for r in coded]
            assert abs(lo["vs_human"]["kappa_quadratic"] - kappa_quadratic(a, b)) < 1e-12
            assert lo["retest"]["equal"] == sum(max(0, r["step"] - 1) == r["step2"] for r in two)
            for p in res["pairs"]:  # the step part is the registered compare on a table that holds the model's grades
                reg = pa.compare([dict(r, step=max(0, r["step"] - 1)) for r in loaded], *p)
                assert lo["steps"][p] == {"pairs": reg["step_pairs"], "diff": reg["step_diff"],
                                          "boot": reg["step_boot"], "p": reg["step_p"]}
            # a model with gaps: only the episodes it graded count
            g = ms["gaps"]
            key1 = {slot(k): k["code"] for k in pa.read_table(P("key1.csv"), pa.KEY_COLS)}
            key2 = {slot(k): k["code"] for k in pa.read_table(P("key2.csv"), pa.KEY_COLS)}
            has1 = lambda r: int(key1[slot(r)][1:], 16) % 9 != 0
            has2 = lambda r: int(key2[slot(r)][1:], 16) % 5 != 0
            assert g["apart"] and g["graded"] == sum(has1(r) for r in coded) < 90
            assert g["vs_human"]["n"] == g["graded"] == g["vs_human"]["equal"] == g["four"]["n"]
            assert g["graded_second"] == sum(has2(r) for r in two) < 18
            assert g["retest"]["n"] == sum(has1(r) and has2(r) for r in two)
            assert g["retest"]["equal"] == sum(has1(r) and has2(r) and r["step"] == 4 - r["step2"] for r in two)
            for p in res["pairs"]:
                reg = pa.compare([dict(r, step=r["step"] if has1(r) else None) for r in loaded], *p)
                assert g["steps"][p]["pairs"] == reg["step_pairs"] < res["human"]["steps"][p]["pairs"]
                assert g["steps"][p]["diff"] == reg["step_diff"]
            assert text.count("reported apart") == 2 and "not registered" in text and "low\n" in text
            n_models = len(res["models"])
            assert text.count("rows: human grader 0 to 4; columns: model 0 to 4") == n_models
            assert text.count("rows: model's first grading 0 to 4; columns: model's second grading 0 to 4") == n_models
            assert text.count("rows: first grading 0 to 4; columns: second grading 0 to 4") == 1
            assert text.count("    0 | ") == 2 * n_models + 1 and text.count("    4 | ") == 2 * n_models + 1
            assert text.count("grade 4 vs the platform's verdict") == n_models + 1
            assert text.count("step score with the model's grades") == n_models * len(res["pairs"])
            assert text.count("as in the registered analysis") == len(res["pairs"])
            assert "no episodes" in text and "no pairs" in text
            if getattr(args, "show", False):
                print(text)

            def refused(models, apart=(), **over):
                try:
                    run(models, apart, **over)
                except pa.TableError:
                    return True
                return False
            assert refused([])                                                          # no model
            one = [f"same={same[0]},{same[1]}"]
            assert not refused(one)
            assert refused(one, plan1_sha256="0" * 64)                                  # not the plan's hash
            assert refused(one, outcomes_sha256="0" * 64)                               # not the frozen table's hash
            assert refused(one, key_sha256="0" * 64) and refused(one, rekey_sha256="0" * 64)
            assert refused(one, salt="cd" * 32)                                         # not the committed assignment
            t0 = open(P("table.csv")).read()
            trows = pa.read_table(P("table.csv"), pa.TABLE_COLS)
            trows[0]["success"] = str(1 - int(trows[0]["success"]))                     # a verdict changed after the freeze
            with open(P("table.csv"), "w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=pa.TABLE_COLS)
                w.writeheader()
                w.writerows(trows)
            assert refused(one)
            open(P("table.csv"), "w", newline="").write(t0)
            assert not refused(one)
            assert refused([f"same={same[0]},{same[1]}", f"same={low[0]},{low[1]}"])    # a name twice
            assert refused([f"x={same[1]},{same[1]}"])                                  # the second sheet as the first
            assert refused([f"x={same[0]}"])                                            # no second sheet
            bad = model_sheet("bad", "1", lambda c, s: 5)
            assert refused([f"x={bad},{same[1]}"])                                      # a grade out of range
            rows1 = pa.read_table(same[0], pa.SHEET_COLS)
            with open(P("swap.csv"), "w", newline="") as fh:                            # two rows in the wrong order
                w = csv.DictWriter(fh, fieldnames=pa.SHEET_COLS)
                w.writeheader()
                w.writerows([rows1[1], rows1[0]] + rows1[2:])
            assert refused([f"x={P('swap.csv')},{same[1]}"])
            with open(P("short.csv"), "w", newline="") as fh:                           # a row left out
                w = csv.DictWriter(fh, fieldnames=pa.SHEET_COLS)
                w.writeheader()
                w.writerows(rows1[:-1])
            assert refused([f"x={P('short.csv')},{same[1]}"])
    print("selftest ok")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("report")
    for a in ("table", "plan1", "plan1-sha256", "map", "outcomes", "outcomes-sha256", "sheet", "key", "key-sha256",
              "resheet", "rekey", "rekey-sha256"):
        p.add_argument("--" + a, required=True)
    p.add_argument("--salt")
    p.add_argument("--model", action="append")
    p.add_argument("--apart", action="append")
    p.set_defaults(fn=cmd_report)
    p = sub.add_parser("selftest")
    p.add_argument("--show", action="store_true", help="also print the reports on the made-up data")
    p.set_defaults(fn=selftest)
    args = ap.parse_args()
    try:
        args.fn(args)
    except pa.TableError as e:
        sys.exit(f"error: {e}")


if __name__ == "__main__":
    main()
