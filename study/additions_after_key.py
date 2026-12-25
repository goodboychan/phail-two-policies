#!/usr/bin/env python3
"""Descriptions by arm that were added before the key was opened (parts C1 to C6).

Not a registered analysis. It computes the numbers named in the Deviations entry "the day of the key, open
choices fixed, and descriptions added" of PREREGISTRATION.md. Everything it prints is a description; nothing
here is a test of section 2, and nothing decides about a second round.

It runs after `blind_coding.py merge`, on the merged episode table, and uses the loaders and checks of the
registered `prereg_analysis.py` and of `blind_coding.py`, `agent_agreement.py`, `guess_server.py` and
`additions_blind.py`, which must sit in the same folder: the plan against its hash, the assignment against its
commitment, the table against the table of outcomes that was frozen before grading, the score sheets against the
table and the keys, both gradings complete, the manifest as frozen and still equal to the download, and the
guess sheet and the file of recording lengths against the hashes that were published before the key was opened.

    additions_after_key.py report --table T --plan1 P --plan1-sha256 H --map M [--salt S]
        --outcomes FROZEN_TABLE --outcomes-sha256 H
        --sheet S1 --key K1 --key-sha256 H --resheet S2 --rekey K2 --rekey-sha256 H
        --private DIR --guess GUESS_SHEET --guess-sha256 H --lengths LENGTHS --lengths-sha256 H
        --model NAME=FIRST_SHEET,SECOND_SHEET [--model ...] [--apart NAME=FIRST_SHEET,SECOND_SHEET ...]
    additions_after_key.py selftest [--show] [--keep DIR]

DIR is the private folder of `blind_coding.py` (inventory, manifest, freeze record). `selftest` builds a made-up
study of the real shape through `blind_coding.py` (manifest, code, regrade, merge), runs the registered analysis
and `agent_agreement.py` on it, then this report, and checks this report's numbers against a second computation.

What it prints:
  C1  the registered pairs without the block that ran on two stations; put-spoon-in-mug by station
  C2  the platform's verdict words by arm and task; the first grades of the attempts that ran out of time; the
      operator's notes
  C3  the length of the recording by arm, for successes and for the other episodes
  C4  the grader's guess of the arm against the arm, with the exact reference distribution within blocks
  C5  the cause of each failure by arm; the episodes whose frames are shown
  C6  the model graders by arm: whether a step-score result is unchanged under a model, and each model's
      difference from the human grader by arm
"""
import argparse
import contextlib
import csv
import glob
import io
import itertools
import json
import os
import random
import secrets
import statistics
import sys
import tempfile
from collections import Counter, defaultdict
from fractions import Fraction

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import prereg_analysis as pa  # noqa: E402
import blind_coding as bc  # noqa: E402
import agent_agreement as aa  # noqa: E402
import guess_server as gv  # noqa: E402
import additions_blind as ab  # noqa: E402

ARMS = pa.ARMS
SPOON = "put-spoon-in-mug"
MIXED_BLOCK = (SPOON, 7)  # Filing record: the one block with episodes on both stations
STATION_OF_TASK = {"sponge-in-bowl": "A", "marker-in-mug": "B"}  # the names we give the two values
# Filing record: "each folder holds one task: `sponge-in-bowl` in folders 1, 3 and 5, `marker-in-mug` in 2, 4 and
# 6, `put-spoon-in-mug` in 7, 8 and 9. The three folders of a task hold its episodes 1 to 10, 11 to 20 and 21 to
# 30 in plan order." and "Of the `put-spoon-in-mug` episodes, the 20 of folders 7 and 8 have the first value and
# the 10 of folder 9 the second"
TASK_FOLDERS = {"sponge-in-bowl": ("1", "3", "5"), "marker-in-mug": ("2", "4", "6"), SPOON: ("7", "8", "9")}
STATION_OF_FOLDER = {"1": "A", "3": "A", "5": "A", "2": "B", "4": "B", "6": "B", "7": "A", "8": "A", "9": "B"}
FROZEN = ["inventory.csv", "manifest.csv", "episode_table.csv", "key_grade.csv", "key_regrade.csv", "videos.csv"]
# the models of the Deviations entry of 22 December: whether a model is reported apart, and the SHA-256 of its
# two score sheets as the Filing record gives them
MODELS = {
    "gpt-6.2-sol": (False, "8316f39f6eed549b62d55db36b3f485c22b8cfecf7ccf9785d28fcbb49f1bf47",
                    "2595116547ea2e5a26ddef861f6894afc8e578b172e41b50f188a96f556697ec"),
    "claude-sonnet-5-5": (False, "5b8e15c0a2c81b12b8689e58d2bfb30f94601de6385496e9a28f68b36517fbba",
                          "81cbedf4c89c3ad14d73b709298eec7f844b5937cbe0dd8bc57571f817ac8a92"),
    "gemini-4-neon": (False, "9af4a3dd5889f4e62001d9f18e83fa56693af720dc561f271f7dfadb5e4040ce",
                      "95fdf1407d0f949bbb5043cc22406241f0b46692bf4cdf8bc917456c045fa69d"),
    "gemini-robotics-er-2-preview": (True, "05e16b4ffa004be69f228b98c7788dc064291f6d4bec399dc367d5f695a28ab4",
                                     "2849281caa814d8f9672fc9eff703b147a681ef20844b7966dda95d8b5d44b94"),
}
WORDS = tuple(bc.SCORED)  # Success, Fail, Ran out of time, Safety
TIMEOUT = "Ran out of time"
B_EXCHANGE = 10000
slot = aa.slot


# ---------- inputs ----------

def statics_of(run_dir, rel):
    """The statics of one downloaded attempt, with its later edits, as blind_coding.py scan reads them."""
    ep = os.path.join(run_dir, rel)
    st = bc.load_json(open(os.path.join(ep, "static.json")).read())
    ed = os.path.join(ep, "edits.jsonl")
    if os.path.isfile(ed):
        for line in open(ed):
            if line.strip():
                st.update(bc.load_json(line)["data"])
    return st


def check_sha(path, want, label):
    if not path or not want:
        raise pa.TableError(f"the report needs {label} and its published SHA-256")
    got = pa.sha256_file(path)
    if got != want.lower():
        raise pa.TableError(f"{label} does not have the published SHA-256 (it has {got})")
    return got


def read_guesses(path, sheet):
    """{code: guess row}. The guess sheet must hold the rows of the first score sheet, each with a full entry."""
    first = pa.read_table(sheet, pa.SHEET_COLS)
    rows = pa.read_table(path, gv.GUESS_COLS)
    ident = lambda rs: [(r["order"], r["code"], r["task"]) for r in rs]
    if ident(rows) != ident(first):
        raise pa.TableError(f"{path}: its codes, order or tasks are not those of the first score sheet, row by row")
    for r, f in zip(rows, first):
        err = gv.check_entry(r["guess"].strip(), r["sure"].strip(), r["basis"].strip(), r["cause"].strip(),
                             f["step"].strip() != "4")
        if err:
            raise pa.TableError(f"{path}: an entry is missing or not allowed ({err})")
    return {r["code"]: {k: r[k].strip() for k in ("guess", "sure", "basis", "cause")} for r in rows}


def read_lengths(path, sheet):
    """{code: frames of the wrist video}. The file must hold the codes of the first score sheet, in its order."""
    first = pa.read_table(sheet, pa.SHEET_COLS)
    rows = pa.read_table(path, ab.LENGTH_COLS)
    if [r["code"] for r in rows] != [r["code"] for r in first]:
        raise pa.TableError(f"{path}: its codes are not those of the first score sheet, row by row")
    if any(not r[c].isdigit() or int(r[c]) <= 0 for r in rows for c in ab.CAMERAS):
        raise pa.TableError(f"{path}: a number of frames is missing or is not a positive whole number")
    return {r["code"]: int(r["wrist"]) for r in rows}


def episodes(rows, chosen, run_dir, key_path, guesses, frames):
    """One record per episode with an outcome: the table's row with its arm, and what the manifest, the download,
    the guess sheet and the file of lengths hold for it."""
    code_of = {slot(k): k["code"] for k in pa.read_table(key_path, pa.KEY_COLS)}
    out = []
    for r in pa.judged(rows):
        c = chosen.get(r["endpoint"])
        if c is None:
            raise pa.TableError("the table holds an outcome for an episode without a counted attempt in the manifest")
        if int(c["primary"] == "success") != r["success"]:
            raise pa.TableError("an outcome of the table is not the outcome of the manifest")
        st = statics_of(run_dir, c["path"])
        if "workspace_bounds" not in st:
            raise pa.TableError("an attempt of the download has no workspace_bounds")
        parts = c["path"].split("/")
        if len(parts) < 2 or parts[0] != "attempts":
            raise pa.TableError("a path of the manifest does not start with attempts/<folder>")
        e = dict(r, verdict=c["verdict"], notes=c["notes"], folder=parts[1],
                 bounds=json.dumps(st["workspace_bounds"], sort_keys=True), code=code_of.get(slot(r)))
        if r["video"]:
            if e["code"] is None or e["code"] not in guesses or e["code"] not in frames:
                raise pa.TableError("a coded episode has no code, no guess or no recording length")
            e.update(guesses[e["code"]], frames=frames[e["code"]])
        out.append(e)
    if len({e["code"] for e in out if e["video"]}) != sum(1 for e in out if e["video"]):
        raise pa.TableError("two coded episodes share a code")
    return out


# ---------- C1: stations ----------

def stations(eps):
    """Gives every episode its station, "A" or "B", and returns the blocks whose episodes are not on one station.
    The download must hold exactly two values of workspace_bounds, one for all sponge-in-bowl episodes and the
    other for all marker-in-mug episodes."""
    by_task = defaultdict(set)
    for e in eps:
        by_task[e["task"]].add(e["bounds"])
    name = {}
    for task, label in STATION_OF_TASK.items():
        if len(by_task[task]) != 1:
            raise pa.TableError(f"{task} does not have one value of workspace_bounds")
        name[next(iter(by_task[task]))] = label
    if len(name) != 2 or any(e["bounds"] not in name for e in eps):
        raise pa.TableError("the download does not hold exactly the two values of workspace_bounds of the Filing record")
    per_block = defaultdict(set)
    for e in eps:
        e["station"] = name[e["bounds"]]
        per_block[(e["task"], e["block"])].add(e["station"])
        # workspace_bounds is not a column of the frozen inventory, so the allocation is checked against what the
        # Filing record says of it: the folder by the episode's place in the plan of its task (block and slot, not
        # the order of the start times), the station by folder
        if e["folder"] != TASK_FOLDERS[e["task"]][(3 * (e["block"] - 1) + e["slot"] - 1) // 10]:
            raise pa.TableError("an episode is not in the folder of the download that the Filing record gives it")
        if e["station"] != STATION_OF_FOLDER[e["folder"]]:
            raise pa.TableError("an episode's station is not the one that the Filing record gives its folder")
    return sorted(k for k, v in per_block.items() if len(v) > 1)


def two_by_two(eps, a, b, without):
    """The pairs of arms a and b over the blocks that are not in `without`: counts and the mean paired difference."""
    blocks = defaultdict(dict)
    for e in eps:
        if (e["task"], e["block"]) not in without:
            blocks[(e["task"], e["block"])][e["arm"]] = e["success"]
    prs = [(v[a], v[b]) for v in blocks.values() if a in v and b in v]
    c = Counter(prs)
    return {"a": a, "b": b, "pairs": len(prs), "both": c[(1, 1)], "only_a": c[(1, 0)], "only_b": c[(0, 1)],
            "neither": c[(0, 0)],
            "mean_diff": Fraction(sum(x - y for x, y in prs), len(prs)) if prs else None}


def c1(eps, rows):
    mixed = stations(eps)
    if mixed != [MIXED_BLOCK]:
        raise pa.TableError("the blocks on two stations are not the one block that the Filing record names")
    h1 = pa.compare(rows, "mix", "droid")
    pairs = [("mix", "droid", True), ("polaris", "droid", True), ("mix", "polaris", bool(h1["rejected"]))]
    spoon = [e for e in eps if e["task"] == SPOON]
    cell = lambda es: (sum(e["success"] for e in es), len(es))
    return {"h1_rejected": bool(h1["rejected"]),
            "pairs": [dict(two_by_two(eps, a, b, {MIXED_BLOCK}), tested=t) for a, b, t in pairs],
            "all": [dict(two_by_two(eps, a, b, set()), tested=t) for a, b, t in pairs],
            "spoon_map": {b: "".join(e["station"] for e in sorted(spoon, key=lambda e: e["slot"]) if e["block"] == b)
                          for b in sorted({e["block"] for e in spoon})},
            "spoon": {s: {"all": cell([e for e in spoon if e["station"] == s]),
                          **{a: cell([e for e in spoon if e["station"] == s and e["arm"] == a]) for a in ARMS}}
                      for s in ("A", "B")}}


# ---------- C2: the platform's words ----------

def c2(eps):
    words = [w for w in WORDS if any(e["verdict"] == w for e in eps)] + \
        sorted({e["verdict"] for e in eps} - set(WORDS))
    return {"words": words,
            "table": {(a, t): Counter(e["verdict"] for e in eps if e["arm"] == a and e["task"] == t)
                      for a in ARMS for t in pa.TASKS},
            "timeout": {a: Counter(e["step"] for e in eps if e["arm"] == a and e["verdict"] == TIMEOUT
                                   and e["step"] is not None) for a in ARMS},
            "timeout_n": {a: sum(e["arm"] == a and e["verdict"] == TIMEOUT for e in eps) for a in ARMS},
            "notes": [(e["arm"], e["task"], e["block"], e["slot"], e["verdict"], e["notes"])
                      for e in sorted(eps, key=lambda e: (ARMS.index(e["arm"]), pa.TASKS.index(e["task"]),
                                                          e["block"], e["slot"])) if e["notes"].strip()]}


# ---------- C3: the length of the recording ----------

def c3(coded):
    def summ(es):
        fr = sorted(e["frames"] for e in es)
        return None if not fr else {"n": len(fr), "median": statistics.median(fr) / ab.FPS, "min": fr[0] / ab.FPS,
                                    "max": fr[-1] / ab.FPS}
    return {a: {"success": summ([e for e in coded if e["arm"] == a and e["verdict"] == "Success"]),
                "other": summ([e for e in coded if e["arm"] == a and e["verdict"] != "Success"])} for a in ARMS}


# ---------- C4: the guess ----------

def right_dist(blocks):
    """blocks: a list of blocks, each a list of (arm, guess, counted). The exact distribution of the number of
    right guesses among the counted episodes when the arms of each block are exchanged in every way, each way
    equally likely. Returns ({number right: ways}, all ways)."""
    dist, total = Counter({0: 1}), 1
    for eps in blocks:
        per = Counter(sum(a == g and bool(c) for a, (_, g, c) in zip(perm, eps))
                      for perm in itertools.permutations([e[0] for e in eps]))
        nxt = Counter()
        for s, n in dist.items():
            for k, w in per.items():
                nxt[s + k] += n * w
        dist, total = nxt, total * sum(per.values())
    return dist, total


def guess_part(coded, keep):
    """Right guesses among the coded episodes for which keep(e) holds, and the reference within blocks."""
    by_block = defaultdict(list)
    for e in sorted(coded, key=lambda e: (e["task"], e["block"], e["slot"])):
        by_block[(e["task"], e["block"])].append((e["arm"], e["guess"], keep(e)))
    n = sum(1 for e in coded if keep(e))
    right = sum(1 for e in coded if keep(e) and e["guess"] == e["arm"])
    dist, total = right_dist(list(by_block.values()))
    return {"n": n, "right": right, "expected": Fraction(sum(k * w for k, w in dist.items()), total),
            "share": Fraction(sum(w for k, w in dist.items() if k >= right), total)}


def c4(coded):
    words = [w for w in WORDS if any(e["verdict"] == w for e in coded)] + \
        sorted({e["verdict"] for e in coded} - set(WORDS))
    by = lambda field, values: {v: (sum(e["guess"] == e["arm"] for e in coded if e[field] == v),
                                    sum(1 for e in coded if e[field] == v)) for v in values}
    table = lambda keep: {g: {a: sum(e["guess"] == g and e["arm"] == a and keep(e) for e in coded) for a in ARMS}
                          for g in ARMS}
    return {"table": table(lambda e: True), "table_four": table(lambda e: e["step"] == 4),
            "table_below": table(lambda e: e["step"] != 4),
            "all": guess_part(coded, lambda e: True),
            "four": guess_part(coded, lambda e: e["step"] == 4),
            "below": guess_part(coded, lambda e: e["step"] != 4),
            "words": words,
            "verdict": {g: Counter(e["verdict"] for e in coded if e["guess"] == g) for g in ARMS},
            "sure": by("sure", gv.SURE), "basis": by("basis", gv.BASES)}


# ---------- C5: the cause of a failure, and the frames ----------

def frame_picks(coded, seed=pa.SEED):
    """For each arm, one episode judged a success and one not, drawn with the seed of section 5 from the coded
    episodes in the order of task, block and slot."""
    rng = random.Random(seed)
    pool = sorted(coded, key=lambda e: (pa.TASKS.index(e["task"]), e["block"], e["slot"]))
    out = {}
    for a in ARMS:
        for ok in (1, 0):
            cand = [e for e in pool if e["arm"] == a and e["success"] == ok]
            out[(a, ok)] = rng.choice(cand) if cand else None
    return out


def c5(coded):
    below = [e for e in coded if e["step"] != 4]
    return {"n": {a: sum(e["arm"] == a for e in below) for a in ARMS},
            "table": {a: Counter(e["cause"] for e in below if e["arm"] == a) for a in ARMS},
            "frames": frame_picks(coded)}


# ---------- C6: the model graders by arm ----------

def sign(x):
    return "+" if x > 0 else "-" if x < 0 else "0"


def unchanged(human, model):
    """Part C6: the same decision at 0.05 of the exact sign-flip test, and the same sign of the mean paired
    difference (a difference of zero is its own sign). None if either has no pairs."""
    if human is None or model is None:
        return None
    same_decision = (human["p"] < pa.ALPHA) == (model["p"] < pa.ALPHA)
    same_sign = sign(human["diff"]) == sign(model["diff"])
    return {"unchanged": same_decision and same_sign, "same_decision": same_decision, "same_sign": same_sign,
            "human": (human["p"] < pa.ALPHA, sign(human["diff"])), "model": (model["p"] < pa.ALPHA, sign(model["diff"]))}


def arm_error(coded, first, seed=pa.SEED, b=B_EXCHANGE):
    """A model's grade minus the human grader's first grade, by arm; the largest difference between two arms of
    its mean; and the share of b exchanges of the arms within blocks that give a difference at least as large."""
    d = {slot(e): first[slot(e)] - e["step"] for e in coded if first.get(slot(e)) is not None}

    def spread(arm_of):
        tot = defaultdict(lambda: [0, 0])
        for s, v in d.items():
            tot[arm_of[s]][0] += v
            tot[arm_of[s]][1] += 1
        means = [Fraction(t, n) for t, n in tot.values()]
        return max(means) - min(means) if len(means) > 1 else None

    arm_of = {slot(e): e["arm"] for e in coded}
    per = {}
    for a in ARMS:
        vs = [v for s, v in d.items() if arm_of[s] == a]
        per[a] = {"n": len(vs), "mean": Fraction(sum(vs), len(vs)) if vs else None,
                  "differ": sum(v != 0 for v in vs)}
    obs = spread(arm_of)
    if obs is None:
        return {"per": per, "spread": None, "share": None}
    blocks = defaultdict(list)
    for e in sorted(coded, key=lambda e: (pa.TASKS.index(e["task"]), e["block"], e["slot"])):
        blocks[(e["task"], e["block"])].append(e)
    blocks = [([slot(e) for e in es], [e["arm"] for e in es]) for es in blocks.values()]
    rng = random.Random(seed)
    hits = 0
    for _ in range(b):
        new = {}
        for slots, arms in blocks:
            sh = list(arms)
            rng.shuffle(sh)
            new.update(zip(slots, sh))
        s = spread(new)
        hits += s is not None and s >= obs
    return {"per": per, "spread": obs, "share": hits / b}


def c6(rows, coded, models):
    """models: [(name, first, second, apart)] as agent_agreement.py takes them."""
    res = aa.compute(rows, models)
    out = {"pairs": res["pairs"], "human": res["human"]["steps"], "models": []}
    for (name, first, _, apart), m in zip(models, res["models"]):
        out["models"].append({"name": name, "apart": apart, "steps": m["steps"],
                              "unchanged": {p: unchanged(res["human"]["steps"][p], m["steps"][p]) for p in res["pairs"]},
                              "error": arm_error(coded, first)})
    return out


# ---------- report ----------

def compute(rows, eps, models):
    coded = [e for e in eps if e["video"]]
    return {"episodes": len(eps), "coded": len(coded), "c1": c1(eps, rows), "c2": c2(eps), "c3": c3(coded),
            "c4": c4(coded), "c5": c5(coded), "c6": c6(rows, coded, models)}


def fq(x, digits=3):
    return "not defined" if x is None else f"{float(x):+.{digits}f}"


def frac(v):
    return f"{v[0]}/{v[1]}"


def render(res):
    print("DESCRIPTIONS ADDED BEFORE THE KEY WAS OPENED (not registered; Deviations; no test of section 2)")
    print(f"episodes with an outcome {res['episodes']}, coded {res['coded']}")

    c = res["c1"]
    print(f"\nC1. THE TWO STATIONS (without block {MIXED_BLOCK[1]} of {MIXED_BLOCK[0]}; no p-value, no interval)")
    for with_block, without in zip(c["all"], c["pairs"]):
        a, b = without["a"], without["b"]
        if without["tested"]:
            print(f"  {a} vs {b}: pairs {without['pairs']}; both successes {without['both']}, only {a} "
                  f"{without['only_a']}, only {b} {without['only_b']}, neither {without['neither']}; mean paired "
                  f"difference {fq(without['mean_diff'])} (with the block: pairs {with_block['pairs']}, "
                  f"{fq(with_block['mean_diff'])})")
        else:
            print(f"  {a} vs {b} (not tested, H1 was not rejected): pairs {without['pairs']}; mean paired difference "
                  f"{fq(without['mean_diff'])} (with the block: pairs {with_block['pairs']}, "
                  f"{fq(with_block['mean_diff'])})")
    print(f"  {SPOON}, successes by station (A: the station of sponge-in-bowl; B: that of marker-in-mug)")
    for s in ("A", "B"):
        print(f"    station {s}: all arms {frac(c['spoon'][s]['all'])}; "
              + ", ".join(f"{a} {frac(c['spoon'][s][a])}" for a in ARMS))
    print(f"  station of every episode of {SPOON}, by block, in the order of its slots: "
          + ", ".join(f"{b}: {v}" for b, v in c["spoon_map"].items()))
    print("  sponge-in-bowl ran on station A only and marker-in-mug on station B only: for these two a task and "
          "its station cannot be told apart")

    c = res["c2"]
    print("\nC2. THE PLATFORM'S WORDS (counted attempts)")
    print("  " + f"{'arm':<8} {'task':<18} " + " | ".join(c["words"]))
    for a in ARMS:
        for t in pa.TASKS:
            print("  " + f"{a:<8} {t:<18} " + " | ".join(f"{c['table'][(a, t)][w]:>{len(w)}d}" for w in c["words"]))
    print(f"  attempts with '{TIMEOUT}': the human grader's first grades, by arm (grade: episodes)")
    for a in ARMS:
        g = c["timeout"][a]
        print(f"    {a:<8} {c['timeout_n'][a]} attempts; " + (", ".join(f"{k}: {g[k]}" for k in sorted(g)) or "none graded"))
    print(f"  the operator's notes, word for word ({len(c['notes'])} attempts have one)")
    for a, t, b, s, w, note in c["notes"]:
        print(f"    {a:<8} {t} block {b} slot {s} [{w}]: {json.dumps(note, ensure_ascii=False)}")

    c = res["c3"]
    print("\nC3. THE LENGTH OF THE RECORDING (frames of the wrist video of the coded copy / 30; not a time to "
          "success; no test)")
    for a in ARMS:
        for k, label in (("success", "verdict Success"), ("other", "other verdicts")):
            v = c[a][k]
            print(f"  {a:<8} {label:<16} " + ("no episodes" if v is None else
                  f"{v['n']} episodes, median {v['median']:.1f} s, shortest {v['min']:.1f} s, longest {v['max']:.1f} s"))

    c = res["c4"]
    print("\nC4. THE GRADER'S GUESS OF THE ARM")
    for k, tk, label in (("all", "table", "all coded episodes"), ("four", "table_four", "episodes graded 4"),
                         ("below", "table_below", "episodes graded below 4")):
        v = c[k]
        print(f"  {label}: guess (rows) against arm (columns: " + ", ".join(ARMS) + ")")
        for g in ARMS:
            print(f"    {g:<8} " + " ".join(f"{c[tk][g][a]:3d}" for a in ARMS))
        print(f"    right {v['right']} of {v['n']}; expected under the exchange of arms within blocks "
              f"{float(v['expected']):.2f}; exact share of the exchanges with at least as many right "
              f"{pa.fmt_p(float(v['share']))} (a reference, not a test of section 2)")
    print("  right guesses by how sure: " + ", ".join(f"{k}: {frac(c['sure'][k])}" for k in gv.SURE))
    print("  right guesses by what the guess rests on: " + ", ".join(f"{k}: {frac(c['basis'][k])}" for k in gv.BASES))
    print("  guess (rows) against the platform's verdict (columns: " + " | ".join(c["words"]) + ")")
    for g in ARMS:
        print(f"    {g:<8} " + " | ".join(f"{c['verdict'][g][w]:>{len(w)}d}" for w in c["words"]))
    print("  the grader has seen every outcome and a guess can follow it; the exchange holds the guesses and the "
          "grades fixed; no line here isolates what the motion gives away")

    c = res["c5"]
    print("\nC5. THE CAUSE OF A FAILURE (episodes graded below 4; no test)")
    print("  " + f"{'cause':<26}" + " ".join(f"{a:>8}" for a in ARMS))
    for cid, name, _ in gv.CAUSES:
        print("  " + f"{cid} {name:<24}" + " ".join(f"{c['table'][a][cid]:8d}" for a in ARMS))
    print("  " + f"{'episodes graded below 4':<26}" + " ".join(f"{c['n'][a]:8d}" for a in ARMS))
    print("  the episodes whose frames are shown (drawn with the seed of section 5)")
    for a in ARMS:
        for ok, label in ((1, "success"), (0, "no success")):
            e = c["frames"][(a, ok)]
            print(f"    {a:<8} {label:<10} " + ("none" if e is None else
                  f"{e['task']} block {e['block']} slot {e['slot']} (code {e['code']})"))

    c = res["c6"]
    print("\nC6. THE MODEL GRADERS BY ARM (descriptions; the human grader is one grader, not the truth, and saw the "
          "videos with the rubric in Korean, a model saw frames 2 s apart with the English text, in its vendor's tool)")
    for apart in (False, True):
        for m in (m for m in c["models"] if m["apart"] == apart):
            print(f"  {m['name']}" + (" (reported apart from the other models)" if apart else ""))
            for p in c["pairs"]:
                u = m["unchanged"][p]
                if u is None:
                    print(f"    step score, {p[0]} vs {p[1]}: not defined, no pairs")
                    continue
                word = lambda x: ("rejects" if x[0] else "does not reject") + f", sign {x[1]}"
                print(f"    step score, {p[0]} vs {p[1]}: " + ("UNCHANGED" if u["unchanged"] else "CHANGED")
                      + f" under the model (human grader: {word(u['human'])}; model: {word(u['model'])}; exact "
                        f"sign-flip p {pa.fmt_p(c['human'][p]['p'])} and {pa.fmt_p(m['steps'][p]['p'])})")
            e = m["error"]
            for a in ARMS:
                v = e["per"][a]
                print(f"    model minus human grader, {a:<8} " + ("no episodes" if not v["n"] else
                      f"mean {fq(v['mean'], 2)} over {v['n']} episodes, grades differ in {v['differ']} of {v['n']}"))
            print("    largest difference between two arms of that mean: " + ("not defined" if e["spread"] is None else
                  f"{float(e['spread']):.2f}; share of {B_EXCHANGE} random exchanges of the arms within blocks with "
                  f"a difference at least as large {pa.fmt_p(e['share'])} (an estimate; it is about the means of the "
                  f"signed differences only)"))
    print("\nby-arm reference shares printed here, outside the registered analysis: 3 exact ones in C4 and one "
          "estimate for each model in C6; agent_agreement.py prints up to three exact p-values for each model")


def cmd_report(args, commitment=None, expected=MODELS):
    sha1 = pa.check_plan_hash(args.plan1, args.plan1_sha256, "--plan1-sha256")
    planned = pa.plan_rows(args.plan1, 1)
    m = pa.load_map(args.map, args.salt, commitment or pa.MAP_COMMITMENT, planned)
    frozen = pa.check_outcomes(args.table, args.outcomes, args.outcomes_sha256)
    k1 = pa.check_grades(args.table, "step", args.sheet, args.key, args.key_sha256)
    k2 = pa.check_grades(args.table, "step2", args.resheet, args.rekey, args.rekey_sha256)
    rows = pa.load_round(args.table, args.plan1, 1, m)
    pa.validate_grading(rows)
    gsha = check_sha(args.guess, args.guess_sha256, "the guess sheet")
    lsha = check_sha(args.lengths, args.lengths_sha256, "the file of recording lengths")
    if not args.private or not os.path.isdir(args.private):
        raise pa.TableError("the report needs --private: the private folder of blind_coding.py")
    try:
        # as blind_coding.py merge: everything frozen at `code` and `regrade` is unchanged, the download still
        # equals the inventory, the manifest is what the rules give, and every source video is the coded one
        d = bc.check_frozen(args.private, FROZEN)
        planned_, chosen, _, _, run_dir = bc.counted(args.private, args.plan1)
        if bc.source_hashes(bc.placed(planned_, chosen), run_dir) != \
                bc.read_csv(os.path.join(args.private, "videos.csv"), bc.VIDEO_COLS):
            raise bc.CodingError("the source videos are not those that were coded for the first grading")
    except bc.CodingError as e:
        raise pa.TableError(f"the private folder or the download is not as frozen: {e}")
    if (d["episode_table.csv"], d["key_grade.csv"], d["key_regrade.csv"]) != (frozen, k1, k2):
        raise pa.TableError("the table of outcomes or a key that was given is not the one frozen in the private folder")
    eps = episodes(rows, chosen, run_dir, args.key, read_guesses(args.guess, args.sheet),
                   read_lengths(args.lengths, args.sheet))
    head = [f"plan of round 1: canonical sha256 {sha1}",
            f"table of outcomes frozen before grading: sha256 {frozen}; the table adds only the grades",
            f"keys: sha256 {k1} and {k2}",
            f"human grader's score sheets: sha256 {pa.sha256_file(args.sheet)} and {pa.sha256_file(args.resheet)}",
            f"inventory and manifest: sha256 {pa.sha256_file(os.path.join(args.private, 'inventory.csv'))} and "
            f"{pa.sha256_file(os.path.join(args.private, 'manifest.csv'))}, as frozen; the download still equals "
            f"the inventory and the source videos are those that were coded",
            f"guess sheet: sha256 {gsha}; recording lengths: sha256 {lsha}"]
    models, names = [], set()
    for text, apart in [(t, False) for t in args.model or []] + [(t, True) for t in args.apart or []]:
        name, first, second = aa.parse_model(text)
        if name in names:
            raise pa.TableError(f"model {name} is given twice")
        names.add(name)
        if name not in expected or expected[name][0] != apart:
            raise pa.TableError(f"{name} is not a declared model, or is not given in its declared group")
        if (pa.sha256_file(first), pa.sha256_file(second)) != tuple(expected[name][1:]):
            raise pa.TableError(f"{name}: a score sheet does not have the SHA-256 of the Filing record")
        models.append((name, aa.model_grades(first, args.key), aa.model_grades(second, args.rekey), apart))
        head.append(f"{name}: score sheets sha256 {pa.sha256_file(first)} and {pa.sha256_file(second)}, as in the "
                    f"Filing record")
    if names != set(expected):
        raise pa.TableError("the models given are not the declared ones: " + ", ".join(sorted(expected)))
    res = compute(rows, eps, models)
    body = io.StringIO()
    with contextlib.redirect_stdout(body):
        render(res)
    print("\n".join(head) + "\n")
    print(body.getvalue(), end="")
    return res


# ---------- self-test: a made-up study through the whole chain ----------

def made_up_study(root, rng, rates, station_of=None, guess_skill=0.5, model_bias=None, folder_of=None, late=()):
    """Builds a made-up study of the real shape in `root` through blind_coding.py: a download, the manifest, the
    coded folders, both gradings, the merged table, the guess sheet, the lengths and three model sheets.
    Returns the paths and the truth by endpoint name."""
    P = lambda *n: os.path.join(root, *n)
    ns = argparse.Namespace
    plan = pa.synthetic_plan(1, rng)
    json.dump(plan, open(P("plan.json"), "w"))
    planned = pa.plan_rows(P("plan.json"), 1)
    m = {}
    for t in pa.TASKS:
        for b in range(1, pa.ROUND_SHAPE[1][0] + 1):
            names = [n for _, tt, bb, _, n in planned if (tt, bb) == (t, b)]
            for n, arm in zip(names, rng.sample(ARMS, 3)):
                m[n] = arm
    salt = "ab" * 32
    order = [n for *_, n in sorted(planned, key=lambda r: (pa.TASKS.index(r[1]), r[2], r[4]))]
    commitment = pa.map_commitment(m, salt, order)
    json.dump(m, open(P("map.json"), "w"))
    with open(P("filed.yaml"), "w") as f:
        f.write("# a made-up filed plan\nendpoints:\n")
        for n in order:
            f.write(f'  - {{name: {n}, kind: image, wire: websocket, image: "repo/image@{pa.ARM_DIGEST[m[n]]}"}}\n')
    bounds = {"A": {"x": [0.2, 0.7], "z": [0.0, 0.6]}, "B": {"x": [0.25, 0.75], "z": [0.0, 0.6]}}
    truth, run, place = {}, P("run"), Counter()
    for idx, (_, task, block, sl, name) in enumerate(planned, start=1):
        place[task] += 1  # the episode's place in the plan of its task; the folders hold ten places each
        assert place[task] == 3 * (block - 1) + sl
        folder = (folder_of or (lambda t, k: TASK_FOLDERS[t][(k - 1) // 10]))(task, place[task])
        station = (station_of or (lambda t, k, f: STATION_OF_FOLDER[f]))(task, place[task], folder)
        ok = rng.random() < rates[m[name]]
        word = "Success" if ok else rng.choice(["Fail", "Fail", TIMEOUT, "Safety"])
        frames = 2700 if word == TIMEOUT else rng.randrange(300, 2400)
        note = rng.choice(["", "", "", "gripper slipped, \"twice\"", "table bumped; restarted"])
        truth[name] = {"arm": m[name], "task": task, "block": block, "slot": sl, "success": int(ok), "word": word,
                       "station": station, "frames": frames, "note": note}
        ep = os.path.join(run, "attempts", folder, "episodes", "000000000000", f"{idx:012d}")
        os.makedirs(ep)
        st = {"eval.task_id": task, "inference.policy.label": name, "eval.episode_index": 0,
              "eval.meta.episode_position": str(idx - 1), "task": "Put it in", "eval.clutter": ["Pen"],
              "eval.external_camera": "left", "workspace_bounds": bounds[station]}
        if note:
            st["eval.notes"] = note
        json.dump(st, open(os.path.join(ep, "static.json"), "w"))
        # `late`: places of the spoon task whose start times are exchanged with the place after them
        when = idx + (1 if (task == SPOON and place[task] in late) else -1 if (task == SPOON and place[task] - 1 in late) else 0)
        json.dump({"uid": secrets.token_hex(16), "created_ts_ns": 10 ** 18 + when}, open(os.path.join(ep, "meta.json"), "w"))
        open(os.path.join(ep, "edits.jsonl"), "w").write(json.dumps({"op": "set_static", "data": {"eval.outcome": word}}) + "\n")
        for k, (src, _) in enumerate(bc.CAMERAS):
            open(os.path.join(ep, src), "wb").write(ab.fake_mp4(frames + k))

    def copier(src, dst, crop):  # stands in for the video step: a new file with the source's number of frames
        open(dst, "wb").write(ab.fake_mp4(ab.frame_count(open(src, "rb").read())))

    priv, grade, regrade = P("private"), P("grade"), P("regrade")
    bc.quiet(bc.cmd_manifest, ns(run_dir=run, plan=P("plan.json"), private=priv))
    bc.quiet(bc.cmd_code, ns(plan=P("plan.json"), out=grade, private=priv, crop=None), copier=copier)
    key = bc.read_csv(os.path.join(priv, "key_grade.csv"), bc.KEY_COLS)
    name_of = {k["code"]: k["endpoint"] for k in key}
    for name, t in truth.items():  # the first grade: 4 for most successes, and for a few failures
        t["step"] = (4 if rng.random() < 0.9 else 3) if t["success"] else (4 if rng.random() < 0.06 else rng.randrange(0, 4))

    def fill(folder, out, grade_of):
        rows = bc.read_csv(os.path.join(folder, "score_sheet.csv"), bc.SHEET_COLS)
        with open(out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=bc.SHEET_COLS)
            w.writeheader()
            for r in rows:
                w.writerow(dict(r, step=grade_of(r["code"]), note=""))
        return out

    sheet1 = fill(grade, P("sheet1.csv"), lambda c: truth[name_of[c]]["step"])
    bc.quiet(bc.cmd_regrade, ns(plan=P("plan.json"), out=regrade, private=priv), copier=copier)
    rekey = bc.read_csv(os.path.join(priv, "key_regrade.csv"), bc.KEY_COLS)
    rename = {k["code"]: k["endpoint"] for k in rekey}
    for k in rekey:
        t = truth[k["endpoint"]]
        t["step2"] = max(0, t["step"] - (rng.random() < 0.3))
    sheet2 = fill(regrade, P("sheet2.csv"), lambda c: truth[rename[c]]["step2"])
    bc.quiet(bc.cmd_merge, ns(plan=P("plan.json"), sheet=sheet1, resheet=sheet2, private=priv, out=P("table.csv")))
    # the guess: right with probability guess_skill, else one of the two other arms; a cause for a grade below 4
    store = gv.Store(grade, sheet1, P("guess"))
    for r in list(store.rows):
        t = truth[name_of[r["code"]]]
        t["guess"] = t["arm"] if rng.random() < guess_skill else rng.choice([a for a in ARMS if a != t["arm"]])
        t["sure"], t["basis"] = rng.choice(gv.SURE), rng.choice(gv.BASES)
        t["cause"] = rng.choice(gv.CAUSE_IDS) if t["step"] != 4 else ""
        assert store.save_guess(int(r["order"]), t["guess"], t["sure"], t["basis"], "") is None
        if t["step"] != 4:
            assert store.save_cause(int(r["order"]), t["cause"]) is None
    assert store.n_done() == 90
    store.close()
    ab.write_lengths(P("lengths.csv"), ab.lengths(grade))
    # model sheets: one with the human grader's grades, one a step lower for one arm, one without answers
    bias = model_bias or {"droid": 0, "polaris": 0, "mix": -1}
    models = {}
    for mname, fn in (("same", lambda t, col: t[col]),
                      ("biased", lambda t, col: min(4, max(0, t[col] + bias[t["arm"]]))),
                      ("silent", lambda t, col: "")):
        models[mname] = (fill(grade, P(f"{mname}1.csv"), lambda c: fn(truth[name_of[c]], "step")),
                         fill(regrade, P(f"{mname}2.csv"), lambda c: fn(truth[rename[c]], "step2")))
    args = ns(table=P("table.csv"), plan1=P("plan.json"), plan1_sha256=pa.plan_sha256(P("plan.json")),
              map=P("map.json"), salt=salt, outcomes=os.path.join(priv, "episode_table.csv"),
              outcomes_sha256=pa.sha256_file(os.path.join(priv, "episode_table.csv")), sheet=sheet1,
              key=os.path.join(priv, "key_grade.csv"), key_sha256=pa.sha256_file(os.path.join(priv, "key_grade.csv")),
              resheet=sheet2, rekey=os.path.join(priv, "key_regrade.csv"),
              rekey_sha256=pa.sha256_file(os.path.join(priv, "key_regrade.csv")),
              private=priv, guess=store.sheet_path, guess_sha256=pa.sha256_file(store.sheet_path),
              lengths=P("lengths.csv"), lengths_sha256=pa.sha256_file(P("lengths.csv")),
              model=[f"same={models['same'][0]},{models['same'][1]}", f"biased={models['biased'][0]},{models['biased'][1]}"],
              apart=[f"silent={models['silent'][0]},{models['silent'][1]}"],
              filed_plan=P("filed.yaml"), plan2=None, plan2_sha256=None, map2=None, salt2=None, commit2=None,
              filed_plan2=None, filed_plan2_sha256=None, outcomes2=None, outcomes2_sha256=None)
    return args, truth, commitment, name_of


def selftest(args=None):
    show, keep = getattr(args, "show", False), getattr(args, "keep", None)
    def declared(a, groups=None):  # the made-up models as a declaration: group, and the hashes of their sheets
        out = {}
        for text, apart in [(t, False) for t in a.model] + [(t, True) for t in a.apart]:
            name, first, second = aa.parse_model(text)
            out[name] = ((groups or {}).get(name, apart), pa.sha256_file(first), pa.sha256_file(second))
        return out
    # the exact reference of C4 against a slow count over every joint exchange of two blocks
    blocks = [[("droid", "mix", True), ("polaris", "polaris", True), ("mix", "mix", False)],
              [("mix", "mix", True), ("droid", "droid", True), ("polaris", "droid", True)]]
    dist, total = right_dist(blocks)
    slow = Counter()
    for p1 in itertools.permutations(["droid", "polaris", "mix"]):
        for p2 in itertools.permutations(["mix", "droid", "polaris"]):
            slow[sum(a == g and c for a, (_, g, c) in zip(p1, blocks[0]))
                 + sum(a == g and c for a, (_, g, c) in zip(p2, blocks[1]))] += 1
    assert dist == slow and total == 36 and sum(dist.values()) == 36
    # one block, guesses droid polaris mix: 0 right in 2 of the 6 orders, 1 right in 3, 3 right in 1
    assert right_dist([[("droid", "droid", True), ("polaris", "polaris", True), ("mix", "mix", True)]]) == \
        (Counter({0: 2, 1: 3, 3: 1}), 6)
    assert right_dist([]) == (Counter({0: 1}), 1)
    assert unchanged({"p": 0.01, "diff": 0.5}, {"p": 0.04, "diff": 0.1})["unchanged"]
    assert not unchanged({"p": 0.01, "diff": 0.5}, {"p": 0.06, "diff": 0.1})["unchanged"]       # another decision
    assert not unchanged({"p": 0.2, "diff": 0.5}, {"p": 0.3, "diff": -0.1})["unchanged"]        # another sign
    assert not unchanged({"p": 0.2, "diff": 0.0}, {"p": 0.3, "diff": 0.1})["unchanged"]         # zero is its own sign
    assert unchanged({"p": 0.2, "diff": 0.0}, {"p": 0.3, "diff": 0.0})["unchanged"]
    assert unchanged(None, {"p": 0.3, "diff": 0.0}) is None and unchanged({"p": 0.3, "diff": 0.0}, None) is None

    def refused(fn, *a, **k):
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                fn(*a, **k)
        except pa.TableError:
            return True
        return False

    tmp_ctx = None
    if keep:
        if os.path.exists(keep) and os.listdir(keep):
            raise SystemExit(f"{keep} exists and is not empty")
        os.makedirs(keep, exist_ok=True)
        tmp = keep
    else:
        tmp_ctx = tempfile.TemporaryDirectory()
        tmp = tmp_ctx.name
    try:
        cases = (("rejected", 7, {"droid": 0.1, "polaris": 0.5, "mix": 0.9}),
                 ("not-rejected", 8, {"droid": 0.5, "polaris": 0.5, "mix": 0.5}))
        for label, seed, rates in cases:
            rng = random.Random(seed)
            root = os.path.join(tmp, label)
            os.makedirs(root)
            a, truth, c0, name_of = made_up_study(root, rng, rates)
            texts = {}
            for name, fn, kw in (("analyse", pa.cmd_analyse, {"commitment": c0, "plan_sha": pa.sha256_file(a.filed_plan)}),
                                 ("agreement", aa.cmd_report, {"commitment": c0}),
                                 ("additions", cmd_report, {"commitment": c0, "expected": declared(a)})):
                out = io.StringIO()
                with contextlib.redirect_stdout(out):
                    r = fn(a, **kw)
                texts[name] = out.getvalue()
                if name == "additions":
                    res = r
                if keep:
                    open(os.path.join(root, f"output_{name}.txt"), "w").write(out.getvalue())
            text = texts["additions"]
            if show:
                print(text)
            T = list(truth.values())
            assert res["episodes"] == 90 and res["coded"] == 90
            rows = pa.load_round(a.table, a.plan1, 1, json.load(open(a.map)))
            gate = pa.compare(rows, "mix", "droid")["rejected"]
            assert gate == (label == "rejected"), "the two cases cover both forms of the gate"
            # C1, counted again from the truth
            block_of = defaultdict(dict)
            for t in T:
                block_of[(t["task"], t["block"])][t["arm"]] = t
            keep_blocks = [v for k, v in block_of.items() if k != MIXED_BLOCK]
            assert len(keep_blocks) == 29
            for got, (x, y) in zip(res["c1"]["pairs"], (("mix", "droid"), ("polaris", "droid"), ("mix", "polaris"))):
                prs = [(v[x]["success"], v[y]["success"]) for v in keep_blocks]
                assert (got["a"], got["b"], got["pairs"]) == (x, y, 29)
                assert (got["both"], got["only_a"], got["only_b"], got["neither"]) == (
                    prs.count((1, 1)), prs.count((1, 0)), prs.count((0, 1)), prs.count((0, 0)))
                assert got["mean_diff"] == Fraction(sum(p - q for p, q in prs), 29)
                assert got["tested"] == (gate or (x, y) != ("mix", "polaris"))
            assert res["c1"]["all"][0]["pairs"] == 30
            assert res["c1"]["all"][0]["mean_diff"] == Fraction(sum(v["mix"]["success"] - v["droid"]["success"]
                                                                    for v in block_of.values()), 30)
            sp = [t for t in T if t["task"] == SPOON]
            assert res["c1"]["spoon_map"] == {b: "AAB" if b == 7 else "AAA" if b < 7 else "BBB" for b in range(1, 11)}
            assert "7: AAB" in text
            assert res["c1"]["spoon"]["A"]["all"] == (sum(t["success"] for t in sp if t["station"] == "A"), 20)
            assert res["c1"]["spoon"]["B"]["all"] == (sum(t["success"] for t in sp if t["station"] == "B"), 10)
            for s in "AB":
                assert sum(res["c1"]["spoon"][s][x][1] for x in ARMS) == res["c1"]["spoon"][s]["all"][1]
                for x in ARMS:
                    mine = [t for t in sp if t["station"] == s and t["arm"] == x]
                    assert res["c1"]["spoon"][s][x] == (sum(t["success"] for t in mine), len(mine))
            assert ("mix vs polaris (not tested" in text) == (not gate)
            c1_block = text.split("C1.")[1].split("C2.")[0]
            assert c1_block.count("both successes") == (3 if gate else 2) and " p " not in c1_block
            # C2
            for x in ARMS:
                for task in pa.TASKS:
                    assert res["c2"]["table"][(x, task)] == Counter(t["word"] for t in T if t["arm"] == x and t["task"] == task)
                assert res["c2"]["timeout"][x] == Counter(t["step"] for t in T if t["arm"] == x and t["word"] == TIMEOUT)
            assert sum(sum(c.values()) for c in res["c2"]["table"].values()) == 90
            assert len(res["c2"]["notes"]) == sum(bool(t["note"]) for t in T) > 0
            assert all(json.dumps(t["note"]) in text for t in T if t["note"])
            # C3
            for x in ARMS:
                fr = sorted(t["frames"] for t in T if t["arm"] == x and t["word"] == "Success")
                got = res["c3"][x]["success"]
                assert (got is None) == (not fr)
                if fr:
                    assert got["n"] == len(fr) and abs(got["median"] - statistics.median(fr) / 30) < 1e-9
                    assert abs(got["min"] - fr[0] / 30) < 1e-9 and abs(got["max"] - fr[-1] / 30) < 1e-9
                oth = [t["frames"] for t in T if t["arm"] == x and t["word"] != "Success"]
                assert (res["c3"][x]["other"] or {"n": 0})["n"] == len(oth)
                if any(t["word"] == TIMEOUT and t["arm"] == x for t in T):
                    assert abs(res["c3"][x]["other"]["max"] - 90.0) < 1e-9
            # C4
            for g in ARMS:
                for x in ARMS:
                    assert res["c4"]["table"][g][x] == sum(t["guess"] == g and t["arm"] == x for t in T)
            right = sum(t["guess"] == t["arm"] for t in T)
            for g in ARMS:
                for x in ARMS:
                    assert res["c4"]["table_four"][g][x] == sum(t["guess"] == g and t["arm"] == x and t["step"] == 4 for t in T)
                    assert res["c4"]["table_four"][g][x] + res["c4"]["table_below"][g][x] == res["c4"]["table"][g][x]
            assert res["c4"]["all"]["right"] == right and res["c4"]["all"]["n"] == 90
            assert res["c4"]["all"]["expected"] == 30         # every block: one right on average, whatever the guesses
            assert res["c4"]["four"]["n"] == sum(t["step"] == 4 for t in T)
            assert res["c4"]["four"]["right"] + res["c4"]["below"]["right"] == right
            assert res["c4"]["four"]["n"] + res["c4"]["below"]["n"] == 90
            mc = random.Random(1)                              # the exact share against 20,000 random exchanges
            hits = 0
            for _ in range(20000):
                tot = 0
                for v in block_of.values():
                    ts = list(v.values())
                    arms = [t["arm"] for t in ts]
                    mc.shuffle(arms)
                    tot += sum(x == t["guess"] for x, t in zip(arms, ts))
                hits += tot >= right
            assert abs(hits / 20000 - float(res["c4"]["all"]["share"])) < 0.012
            assert sum(v[1] for v in res["c4"]["sure"].values()) == 90 == sum(v[1] for v in res["c4"]["basis"].values())
            assert sum(v[0] for v in res["c4"]["sure"].values()) == right
            assert sum(sum(c.values()) for c in res["c4"]["verdict"].values()) == 90
            # C5
            for x in ARMS:
                assert res["c5"]["table"][x] == Counter(t["cause"] for t in T if t["arm"] == x and t["step"] != 4)
                assert res["c5"]["n"][x] == sum(t["arm"] == x and t["step"] != 4 for t in T)
                for ok in (1, 0):
                    e = res["c5"]["frames"][(x, ok)]
                    if any(t["arm"] == x and t["success"] == ok for t in T):
                        assert e["arm"] == x and e["success"] == ok and truth[name_of[e["code"]]]["arm"] == x
                    else:
                        assert e is None
            fresh = episodes(rows, bc.counted(a.private, a.plan1)[1], bc.counted(a.private, a.plan1)[4], a.key,
                             read_guesses(a.guess, a.sheet), read_lengths(a.lengths, a.sheet))
            code = lambda picks: {k: e and e["code"] for k, e in picks.items()}
            assert code(res["c5"]["frames"]) == code(frame_picks(fresh))                     # the same draw again
            # C6
            ms = {x["name"]: x for x in res["c6"]["models"]}
            assert res["c6"]["pairs"] == [("mix", "droid")] + ([("mix", "polaris")] if gate else []) + [("polaris", "droid")]
            for p in res["c6"]["pairs"]:
                assert ms["same"]["unchanged"][p]["unchanged"] and ms["silent"]["unchanged"][p] is None
                reg = pa.compare(rows, *p)
                low = pa.compare([dict(r, step=None if r["step"] is None else
                                       (max(0, r["step"] - 1) if r["arm"] == "mix" else r["step"])) for r in rows], *p)
                u = ms["biased"]["unchanged"][p]
                assert u["same_decision"] == ((reg["step_p"] < 0.05) == (low["step_p"] < 0.05))
                assert u["same_sign"] == (sign(reg["step_diff"]) == sign(low["step_diff"]))
                assert u["unchanged"] == (u["same_decision"] and u["same_sign"])
            e = ms["same"]["error"]
            assert e["spread"] == 0 and e["share"] == 1.0 and all(v["mean"] == 0 and v["differ"] == 0 for v in e["per"].values())
            e = ms["biased"]["error"]
            lowered = sum(t["arm"] == "mix" and t["step"] > 0 for t in T)
            assert e["per"]["mix"]["differ"] == lowered and e["per"]["mix"]["mean"] == Fraction(-lowered, 30)
            assert e["per"]["droid"]["mean"] == 0 and e["spread"] == Fraction(lowered, 30)
            assert e["share"] < 0.01 if lowered >= 15 else True
            assert e == arm_error(fresh, aa.model_grades(a.model[1].split("=")[1].split(",")[0], a.key))  # the same seed
            e = ms["silent"]["error"]
            assert e["spread"] is None and e["share"] is None and all(v["n"] == 0 for v in e["per"].values())
            assert text.count("reported apart") == 1 and "not registered" in text
            defined = [ms[k]["unchanged"][p]["unchanged"] for k in ("same", "biased") for p in res["c6"]["pairs"]]
            assert text.count("UNCHANGED under the model") == sum(defined)
            assert text.count(": CHANGED under the model") == len(defined) - sum(defined)
            assert text.count("not defined, no pairs") == len(res["c6"]["pairs"])            # the model without answers
            assert "RESULT" not in text and "REJECTED" not in text             # no decision of section 2 is printed here
            assert "H1" in texts["analyse"] and "not registered" in texts["agreement"]

            # what must stop the report
            def run(**over):
                b = argparse.Namespace(**{**vars(a), **over})
                return cmd_report(b, commitment=c0, expected=over.get("expected_", declared(a)))
            assert not refused(run)
            assert refused(run, expected_=MODELS)                               # not the declared models
            assert refused(run, expected_=declared(a, {"biased": True}))        # a model in the other group
            assert refused(run, model=a.model[:1])                              # a declared model is missing
            swap = [a.model[0].split("=")[0] + "=" + a.model[1].split("=")[1], a.model[1].split("=")[0] + "=" + a.model[0].split("=")[1]]
            assert refused(run, model=swap)                                     # the sheets of two models exchanged
            twice = [a.model[0], a.model[1].split("=")[0] + "=" + a.model[0].split("=")[1]]
            assert refused(run, model=twice)                                    # one model's sheets under two names
            for k in ("plan1_sha256", "outcomes_sha256", "key_sha256", "rekey_sha256", "guess_sha256", "lengths_sha256"):
                assert refused(run, **{k: "0" * 64}), k
            assert refused(run, salt="cd" * 32) and refused(run, model=[], apart=[]) and refused(run, private=None)
            assert refused(run, guess=None) and refused(run, lengths=None)
            assert refused(run, private=os.path.join(root, "nowhere"))

            def with_file(path, change, field, sha_field):
                """The report on a changed copy of one input, with the copy's own hash."""
                raw = open(path).read()
                alt = path + ".alt"
                open(alt, "w").write(change(raw))
                over = {field: alt}
                if sha_field:
                    over[sha_field] = pa.sha256_file(alt)
                return refused(run, **over)
            lines = lambda raw: raw.split("\n")
            # a guess sheet with two rows exchanged, with an entry removed, with a cause where none is allowed
            assert with_file(a.guess, lambda r: "\n".join([lines(r)[0], lines(r)[2], lines(r)[1]] + lines(r)[3:]),
                             "guess", "guess_sha256")
            assert with_file(a.guess, lambda r: r.replace(",droid,", ",,", 1), "guess", "guess_sha256")
            four = next(c for c, n in name_of.items() if truth[n]["step"] == 4)
            assert with_file(a.guess, lambda r: "\n".join(
                (ln[:-1] + "3,\r" if f",{four}," in ln else ln) for ln in lines(r)), "guess", "guess_sha256")
            # a file of lengths without a row, or with a zero
            assert with_file(a.lengths, lambda r: "\n".join(lines(r)[:-2]) + "\n", "lengths", "lengths_sha256")
            assert with_file(a.lengths, lambda r: "\n".join([lines(r)[0], lines(r)[1].split(",")[0] + ",0,5,5"]
                                                            + lines(r)[2:]), "lengths", "lengths_sha256")
            # the download changed after the manifest was frozen
            victim = sorted(glob.glob(os.path.join(root, "run", "attempts", "*", "episodes", "*", "*", "edits.jsonl")))[0]
            kept = open(victim).read()
            open(victim, "w").write(kept + json.dumps({"op": "set_static", "data": {"eval.notes": "added later"}}) + "\n")
            assert refused(run)
            open(victim, "w").write(kept)
            assert not refused(run)
            # a source video changed after the coding; a private folder whose freeze record lacks an entry
            video = os.path.join(os.path.dirname(victim), bc.CAMERAS[0][0])
            raw = open(video, "rb").read()
            open(video, "wb").write(raw + b"\0")
            assert refused(run)
            open(video, "wb").write(raw)
            fz = os.path.join(a.private, "freeze.json")
            rec = open(fz).read()
            for gone in ("manifest.csv", "videos.csv", "key_regrade.csv"):
                d = json.loads(rec)
                del d[gone]
                open(fz, "w").write(json.dumps(d))
                assert refused(run), gone
            open(fz, "w").write(rec)
            # a table of outcomes that is not the frozen one of the private folder, with its own hash
            alt = a.outcomes + ".copy"
            open(alt, "w").write(open(a.outcomes).read() + "\n")
            assert refused(run, outcomes=alt, outcomes_sha256=pa.sha256_file(alt))
            assert not refused(run)
        # another layout of the folders or the stations than the Filing record's: the report stops
        by_folder = lambda t, k, f: STATION_OF_FOLDER[f]
        usual = lambda t, k: TASK_FOLDERS[t][(k - 1) // 10]
        swap_tasks = {"1": "2", "2": "1"}
        layouts = (
            # block 6 of the spoon task on the other station: 17 and 13 episodes, block 7 still the only mixed block
            ("17-and-13", lambda t, k, f: "B" if t == SPOON and 16 <= k <= 18 else STATION_OF_FOLDER[f], usual, ()),
            ("none-mixed", lambda t, k, f: "A" if t == SPOON and k == 21 else STATION_OF_FOLDER[f], usual, ()),
            # places 20 and 21 of the spoon task exchanged together with their stations: still 20 and 10
            ("exchanged", by_folder, lambda t, k: {20: "9", 21: "8"}.get(k, usual(t, k)) if t == SPOON else usual(t, k), ()),
            # the same, and their start times exchanged too, so that the order of the starts fits the folders
            ("exchanged-with-times", by_folder,
             lambda t, k: {20: "9", 21: "8"}.get(k, usual(t, k)) if t == SPOON else usual(t, k), (20,)),
            # the first folders of sponge-in-bowl and marker-in-mug exchanged; the stations go with the task
            ("other-folder", lambda t, k, f: STATION_OF_TASK.get(t) or STATION_OF_FOLDER[f],
             lambda t, k: swap_tasks.get(usual(t, k), usual(t, k)) if t != SPOON else usual(t, k), ()),
            ("one-misfiled", lambda t, k, f: "A" if t == SPOON and k == 1 else STATION_OF_FOLDER[f],
             lambda t, k: "9" if t == SPOON and k == 1 else usual(t, k), ()))
        for label, st_fn, fo_fn, late in layouts:
            root = os.path.join(tmp, label)
            os.makedirs(root)
            a, _, c0, _ = made_up_study(root, random.Random(3), {"droid": 0.3, "polaris": 0.5, "mix": 0.7},
                                        station_of=st_fn, folder_of=fo_fn, late=late)
            assert refused(cmd_report, a, commitment=c0, expected=declared(a)), label
        # start times of two episodes exchanged, folders as planned: the report runs, the stations are as planned
        root = os.path.join(tmp, "times-only")
        os.makedirs(root)
        a, _, c0, _ = made_up_study(root, random.Random(3), {"droid": 0.3, "polaris": 0.5, "mix": 0.7}, late=(20,))
        with contextlib.redirect_stdout(io.StringIO()):
            res = cmd_report(a, commitment=c0, expected=declared(a))
        assert res["c1"]["spoon_map"][7] == "AAB"
        idx = {(r["block"], r["slot"]): r["run_index"] for r in pa.load_round(a.table, a.plan1, 1, json.load(open(a.map)))
               if r["task"] == SPOON}
        assert (idx[(7, 2)], idx[(7, 3)]) == (21, 20)                          # the starts really are exchanged
    finally:
        if tmp_ctx:
            tmp_ctx.cleanup()
    print("selftest ok" + (f"; the made-up studies and the outputs of the three scripts are in {keep}" if keep else ""))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("report")
    for a in ("table", "plan1", "plan1-sha256", "map", "outcomes", "outcomes-sha256", "sheet", "key", "key-sha256",
              "resheet", "rekey", "rekey-sha256", "private", "guess", "guess-sha256", "lengths", "lengths-sha256"):
        p.add_argument("--" + a, required=True)
    p.add_argument("--salt")
    p.add_argument("--model", action="append")
    p.add_argument("--apart", action="append")
    p.set_defaults(fn=cmd_report)
    p = sub.add_parser("selftest")
    p.add_argument("--show", action="store_true", help="also print the reports on the made-up studies")
    p.add_argument("--keep", help="keep the made-up studies and the outputs in this new folder (the rehearsal)")
    p.set_defaults(fn=selftest)
    args = ap.parse_args()
    try:
        args.fn(args)
    except pa.TableError as e:
        sys.exit(f"error: {e}")


if __name__ == "__main__":
    main()
