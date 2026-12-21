#!/usr/bin/env python3
"""Pre-registered analysis for the Team Chans real-arm study (see PREREGISTRATION.md).

Python 3.12, standard library only. The analysis and the draw of the re-graded episodes use a fixed seed, so the
same input gives the same output.

Episode table: one row per scheduled episode. `blind_coding.py` writes it from the adjudicated download.
  round      1 or 2
  task       task id, e.g. sponge-in-bowl
  block      block number within task and round, from 1 (the plan's entries of that task, in plan order)
  slot       position within the block in the plan's episode order, from 1
  endpoint   the endpoint name used in the plan (mapped to droid, polaris or mix with --map)
  judged     1 if the episode has an outcome under section 4, 0 if it is missing
  success    0 or 1; required when judged is 1, blank when judged is 0
  video      1 if the episode was coded for step grading, 0 or blank if not
  step       highest step reached, 0 to 4, from blind grading; blank before grading
  step2      second blind grade, only for the re-graded episodes
  time_s     optional: seconds from episode start to the platform's success mark; blank unless success is 1
  run_index  optional: position of the counted attempt among all recorded attempts of its task, by start time
  attempts   optional: number of recorded attempts of this scheduled episode

Commands:
  template --plan PLAN [--round N]                   print an empty table in the planned order
  planhash PLAN                                      the SHA-256 of a plan in canonical form (see plan_sha256)
  analyse TABLE --plan1 PLAN1 --plan1-sha256 HEX --map MAP [--salt HEX] --filed-plan YAML
                --outcomes FROZEN_TABLE --outcomes-sha256 HEX
                --sheet SHEET --key KEY --key-sha256 HEX --resheet SHEET2 --rekey KEY2 --rekey-sha256 HEX
                [--plan2 PLAN2 --plan2-sha256 HEX --map2 MAP2 --salt2 HEX --commit2 HEX
                 --filed-plan2 YAML2 --filed-plan2-sha256 HEX --outcomes2 FROZEN_TABLE2 --outcomes2-sha256 HEX]
        PLAN1 is the platform's answer to the filing (or its `resolved` part); its HEX is the canonical SHA-256
        in the Filing record. MAP is a JSON object from endpoint name to arm (or the private file that holds it
        with its salt); it must give the registered commitment MAP_COMMITMENT. YAML is the plan file that was
        filed, with the account id replaced; it must have the registered SHA-256 PLAN_SHA256, and every endpoint
        in it must point to the image of its arm. FROZEN_TABLE is the table of outcomes that `blind_coding.py
        code` wrote before grading; its HEX is the one published before the key was opened, and TABLE may differ
        from it only in the columns step and step2. SHEET and SHEET2 are the grader's committed score sheets of
        the two gradings, KEY and KEY2 the keys with their published hashes; the grades in TABLE must be exactly
        the grades of the sheets, placed by the keys. A second round has no step grading in this script: its
        rows must equal FROZEN_TABLE2.
  regrade TABLE --plan1 PLAN1                        the 18 episodes to grade twice (for the coding script; the grader
                                                     must not see this); needs no mapping, so it runs before unblinding
  power                                              exact power of the primary test
  selftest
"""
import argparse
import contextlib
import csv
import hashlib
import io
import itertools
import json
import math
import os
import random
import re
import sys
import tempfile
from collections import Counter, defaultdict

ARMS = ("droid", "polaris", "mix")
SIM_ORDER = ("droid", "polaris", "mix")  # lowest to highest in the simulator
SIM_RATES = {"droid": (42 + 44 + 54) / 3 / 240, "polaris": (56 + 59 + 61 + 61) / 4 / 240,
             "mix": (87 + 75 + 86 + 74) / 4 / 240}
ALPHA = 0.05
SEED = 20261215
B_BOOT = 10000
CAP_S = 90.0
REGRADE_K = 18
TASKS = ("sponge-in-bowl", "marker-in-mug", "put-spoon-in-mug")
TASK_LETTER = {"sponge-in-bowl": "s", "marker-in-mug": "m", "put-spoon-in-mug": "p"}
ROUND_SHAPE = {1: (10, 3), 2: (15, 2)}  # round: (blocks per task, episodes per block)
PLAN_CAP_S, PLAN_PRESET = 90, "production"
PLAN_RIG, PLAN_START, PLAN_VANTAGE, PLAN_CLUTTER = "franka", "nominal", "droid", (4, 8)
SHEET_COLS = ["order", "code", "task", "step", "note"]
KEY_COLS = ["code", "order", "task", "block", "slot", "endpoint", "uid", "path"]
# Salted commitment of the name-to-arm assignment of round 1 (PREREGISTRATION.md section 3):
# sha256(salt || "s01-1=<arm>,s01-2=<arm>,...,p10-3=<arm>"), names in plan order, salt = 32 random bytes, ASCII text.
MAP_COMMITMENT = "ecb412399d075fae39eec8037dbe35f5f0aa0fa4393ef51b4323f29fb5214f5f"
# SHA-256 of a copy of the plan file of round 1 as filed: the account id replaced, other comment lines at its top,
# one of them with a random nonce (PREREGISTRATION.md section 3).
PLAN_SHA256 = "ae230266c248d45acff30c17b9493906e08878c99b09088a4a4d5cc38ad57242"
# The image of each arm (PREREGISTRATION.md section 1), for the check against the plan file that was filed.
ARM_DIGEST = {
    "droid": "sha256:de9b772c9fbf419cdfb10dce7d3dbf6798f9c1c69a9eb77094e7e32e0fd71b02",
    "polaris": "sha256:0c081d88f868377c106105c14b5b4d5274d9edb87409d5a6b1f05753e3679f1b",
    "mix": "sha256:78ee39a1902f2d77da5ceaa0c4ede8cdef2332014a311dfe61cc3b2aded621b2",
}
TABLE_COLS = ["round", "task", "block", "slot", "endpoint", "judged", "success", "video", "step", "step2", "time_s",
              "run_index", "attempts"]
Z95 = 1.959963984540054


class TableError(Exception):
    pass


# ---------- statistics ----------

def wilson(k, n, z=Z95):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, mid - half), min(1.0, mid + half))


def binom_cdf(k, n, p):
    if k < 0:
        return 0.0
    if k >= n:
        return 1.0
    return sum(math.comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(k + 1))


def exact_sign_test(pos, neg):
    """Two-sided exact sign test on the discordant pairs (the exact McNemar test), doubling the smaller tail."""
    n = pos + neg
    if n == 0:
        return 1.0
    k = min(pos, neg)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def clopper_pearson(k, n, alpha=ALPHA):
    """Exact interval for a binomial proportion. It excludes 0.5 exactly when exact_sign_test(k, n - k) < alpha."""
    if n == 0:
        return (float("nan"), float("nan"))

    def bisect(f, target, increasing):
        lo, hi = 0.0, 1.0
        for _ in range(200):
            mid = (lo + hi) / 2
            if (f(mid) < target) == increasing:
                lo = mid
            else:
                hi = mid
        return (lo + hi) / 2

    lower = 0.0 if k == 0 else bisect(lambda p: 1 - binom_cdf(k - 1, n, p), alpha / 2, True)
    upper = 1.0 if k == n else bisect(lambda p: binom_cdf(k, n, p), alpha / 2, False)
    return (lower, upper)


def signflip_exact(diffs):
    """Two-sided exact sign-flip test of the sum of integer within-block differences."""
    nz = [int(d) for d in diffs if d != 0]
    if not nz:
        return 1.0
    dist = Counter({0: 1})
    for d in nz:
        nxt = Counter()
        for s, c in dist.items():
            nxt[s + d] += c
            nxt[s - d] += c
        dist = nxt
    obs = abs(sum(nz))
    return sum(c for s, c in dist.items() if abs(s) >= obs) / 2 ** len(nz)


def percentile(xs, q):
    xs = sorted(xs)
    i = q * (len(xs) - 1)
    lo, hi = math.floor(i), math.ceil(i)
    return xs[lo] + (xs[hi] - xs[lo]) * (i - lo)


def boot_ci_pairs(prs, seed=SEED, b=B_BOOT):
    """Percentile 95% interval for the mean paired difference; blocks resampled within task. Descriptive."""
    by_task = defaultdict(list)
    for task, d in prs:
        by_task[task].append(d)
    r = random.Random(seed)
    n = len(prs)
    means = []
    for _ in range(b):
        means.append(sum(sum(r.choice(ds) for _ in ds) for ds in by_task.values()) / n)
    return percentile(means, 0.025), percentile(means, 0.975)


def weighted_kappa(a, b, k=5):
    """Linearly weighted Cohen's kappa for two gradings on 0..k-1."""
    n = len(a)
    if n == 0:
        return float("nan")
    w = lambda i, j: 1 - abs(i - j) / (k - 1)
    po = sum(w(x, y) for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(w(i, j) * ca[i] * cb[j] for i in range(k) for j in range(k)) / n ** 2
    return float("nan") if pe == 1 else (po - pe) / (1 - pe)


# ---------- plan ----------

def sha256_file(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def read_table(path, cols=None):
    """Rows of a CSV file. A column name that appears twice is refused; with cols, the header must be exactly cols."""
    with open(path, newline="") as f:
        header = next(csv.reader(f), [])
    if len(set(header)) != len(header):
        raise TableError(f"{path}: a column name appears twice")
    if cols is not None and header != list(cols):
        raise TableError(f"{path}: the columns are not {', '.join(cols)}")
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    if any(None in r or None in r.values() for r in rows):
        raise TableError(f"{path}: a row does not have as many fields as the header")
    return rows


def no_duplicate_keys(pairs):
    keys = [k for k, _ in pairs]
    if len(set(keys)) != len(keys):
        raise TableError("a JSON file names a key twice")
    return dict(pairs)


def load_plan(plan_path):
    d = json.load(open(plan_path), object_pairs_hook=no_duplicate_keys)
    return d.get("resolved") or d  # the platform's answer to a filing holds the resolved plan under "resolved"


def plan_sha256(plan_path):
    """SHA-256 of the resolved plan in a canonical form: JSON with sorted keys, no spaces, UTF-8. It does not
    depend on how the file is laid out, or on whether the file is the whole answer or its `resolved` part."""
    text = json.dumps(load_plan(plan_path), sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def round1_names():
    return [f"{TASK_LETTER[t]}{b:02d}-{i}" for t in TASKS for b in range(1, ROUND_SHAPE[1][0] + 1) for i in (1, 2, 3)]


def plan_rows(plan_path, rnd):
    """(round, task, block, slot, endpoint name) for every scheduled episode, in plan order. The plan must have the
    registered shape: the three tasks, each task as ROUND_SHAPE[rnd] entries (blocks), each entry with that many
    endpoints of one episode each, every name used once in the plan, each entry's order a permutation of its
    own names; the Franka rig, the 90 s limit, the production preset, the nominal start pose, the DROID vantage
    and 4 to 8 clutter objects (the range and the resolved list), with no other limit or preset on an endpoint. Round 1 must use the registered
    names."""
    d = load_plan(plan_path)
    if d.get("rig_shape") != PLAN_RIG:
        raise TableError(f"plan: the rig is not {PLAN_RIG}")
    n_blocks, size = ROUND_SHAPE[rnd]
    entries = defaultdict(list)
    for t in d["tasks"]:
        entries[t["task_id"]].append(t)
    if sorted(entries) != sorted(TASKS):
        raise TableError(f"plan: tasks {sorted(entries)} are not the three tasks of the study")
    rows, seen = [], set()
    for task in TASKS:
        if len(entries[task]) != n_blocks:
            raise TableError(f"plan: {task} has {len(entries[task])} entries, round {rnd} needs {n_blocks}")
        for b, t in enumerate(entries[task], start=1):
            names = [e["name"] for e in t["endpoints"]]
            order = [x.get("endpoint") if isinstance(x, dict) else x for x in t["episode_order"]]
            if len(names) != size or len(set(names)) != size:
                raise TableError(f"plan: {task} block {b} needs {size} different endpoints")
            if any(type(e.get("episodes")) is not int or e["episodes"] != 1 for e in t["endpoints"]):
                raise TableError(f"plan: {task} block {b}: every endpoint must state one episode")
            if any(e.get("cap_per_episode_sec") is not None or e.get("policy_preset") is not None
                   for e in t["endpoints"]):
                raise TableError(f"plan: {task} block {b}: an endpoint has a limit or preset of its own")
            clutter = t.get("clutter") or {}
            if (t.get("start_pose"), t.get("camera_vantage"), clutter.get("count_min"), clutter.get("count_max")) \
                    != (PLAN_START, PLAN_VANTAGE) + PLAN_CLUTTER:
                raise TableError(f"plan: {task} block {b} does not have the registered start pose, vantage and "
                                 f"clutter range")
            objects = t.get("clutter_objects")
            if not isinstance(objects, list) or not PLAN_CLUTTER[0] <= len(objects) <= PLAN_CLUTTER[1]:
                raise TableError(f"plan: {task} block {b} does not list {PLAN_CLUTTER[0]} to {PLAN_CLUTTER[1]} "
                                 f"clutter objects")
            if sorted(order) != sorted(names):
                raise TableError(f"plan: {task} block {b}: the order is not a permutation of the block's endpoints")
            if seen & set(names):
                raise TableError(f"plan: {task} block {b}: an endpoint name is used in another block")
            seen |= set(names)
            if rnd == 1 and sorted(names) != [f"{TASK_LETTER[task]}{b:02d}-{i}" for i in (1, 2, 3)]:
                raise TableError(f"plan: {task} block {b} does not have the registered endpoint names")
            if t.get("cap_per_episode_sec") != PLAN_CAP_S or t.get("policy_preset") != PLAN_PRESET:
                raise TableError(f"plan: {task} block {b} does not have the {PLAN_CAP_S} s limit and the "
                                 f"{PLAN_PRESET} preset")
            rows += [(rnd, task, b, s, name) for s, name in enumerate(order, start=1)]
    total = d.get("episodes_total")
    if total is not None and total != len(rows):
        raise TableError(f"plan: episodes_total {total} but the entries hold {len(rows)} episodes")
    return rows


def plan_scene(plan_path):
    """For each task, the camera sides and the number of different clutter sets over its entries (a report)."""
    out = {}
    for t in load_plan(plan_path)["tasks"]:
        sides, sets = out.setdefault(t["task_id"], (set(), set()))
        sides.add((t.get("external_cameras") or {}).get("side"))
        objects = t.get("clutter_objects")
        if isinstance(objects, list):  # the same objects in another order are the same set
            objects = sorted(json.dumps(o, sort_keys=True) for o in objects)
        sets.add(json.dumps(objects, sort_keys=True))
    return {task: (sorted(map(str, sides)), len(sets)) for task, (sides, sets) in out.items()}


def plan_names(plan_path, rnd=1):
    """The endpoint names of a plan, each mapped to itself (for steps that need no arm)."""
    return {n: n for *_, n in plan_rows(plan_path, rnd)}


def map_commitment(m, salt_hex, names):
    salt_hex = (salt_hex or "").lower()
    if not re.fullmatch(r"[0-9a-f]{64}", salt_hex):
        raise TableError("the salt must be 64 lower-case hexadecimal digits (32 bytes)")
    text = ",".join(f"{n}={m[n]}" for n in names)
    return hashlib.sha256(bytes.fromhex(salt_hex) + text.encode("ascii")).hexdigest()


def load_map(path, salt_hex, commitment, planned, arms=ARMS):
    """The assignment of endpoint names to arms. It must cover exactly the plan's names, give every block each
    of `arms` once, and match the commitment. There is no default: an analysis always needs the assignment."""
    if not path:
        raise TableError("the analysis needs --map: the assignment of endpoint names to arms")
    d = json.load(open(path), object_pairs_hook=no_duplicate_keys)
    m = d.get("mapping", d) if isinstance(d.get("mapping", None), dict) else d
    salt_hex = salt_hex or (d.get("salt_hex") if isinstance(d.get("salt_hex", None), str) else None)
    names = [n for *_, n in sorted(planned, key=lambda r: (TASKS.index(r[1]), r[2], r[4]))]
    if sorted(m) != sorted(names):
        raise TableError("--map must name exactly the endpoints of the plan")
    by_block = defaultdict(list)
    for _, task, block, _, name in planned:
        by_block[(task, block)].append(m[name])
    if any(sorted(v) != sorted(arms) for v in by_block.values()):
        raise TableError(f"--map must give every block each of {', '.join(arms)} once")
    if not salt_hex:
        raise TableError("--map needs a salt, to check the assignment against the commitment")
    if map_commitment(m, salt_hex, names) != commitment:
        raise TableError("the assignment and its salt do not match the commitment")
    return m


def check_filed_plan(path, m, want_sha):
    """The filed plan file must have the recorded SHA-256, and every endpoint in it must point to the image of
    its arm (section 1). Comment lines are not read; an endpoint line must match the pattern in full."""
    if not path or not want_sha:
        raise TableError("the analysis needs the plan file that was filed and its recorded SHA-256")
    got = sha256_file(path)
    if got != want_sha.lower():
        raise TableError(f"the filed plan file does not have the recorded SHA-256 (it has {got})")
    pat = re.compile(r'\s*- \{name: ([\w-]+), kind: image, wire: websocket, image: "([^"\s]+)"\}\s*')
    found = {}
    for line in open(path).read().splitlines():
        if line.lstrip().startswith("#") or "name:" not in line:
            continue
        mt = pat.fullmatch(line)
        if not mt or mt.group(1) in found:
            raise TableError("the filed plan file has an endpoint line that cannot be read, or a name twice")
        found[mt.group(1)] = mt.group(2)
    if sorted(found) != sorted(m):
        raise TableError("the filed plan file does not hold exactly the endpoints of the assignment")
    bad = [n for n in m if not found[n].endswith("@" + ARM_DIGEST[m[n]])]
    if bad:
        raise TableError(f"the filed plan file: {len(bad)} endpoints do not point to the image of their arm")
    return len(found)


# ---------- table ----------

def by_slot(js, tasks=None, size=None):
    """Successes and judged episodes by position within the block: {task or 'ALL': {slot: (k, n)}}. Descriptive."""
    out = {}
    slots = sorted({r["slot"] for r in js}) if tasks is None else list(range(1, size + 1))
    for t in (sorted({r["task"] for r in js}) if tasks is None else list(tasks)) + ["ALL"]:
        sel = [r for r in js if t in ("ALL", r["task"])]
        out[t] = {s: (sum(r["success"] for r in sel if r["slot"] == s), sum(r["slot"] == s for r in sel))
                  for s in slots}
    return out


def opt_int(r, col, lo, hi, line):
    v = (r.get(col) or "").strip()
    if v == "":
        return None
    x = int(v)
    if not lo <= x <= hi:
        raise TableError(f"line {line}: {col} {x} outside {lo}..{hi}")
    return x


def table_rounds(path):
    rounds = {(r.get("round") or "").strip() for r in read_table(path, TABLE_COLS)}
    if not rounds <= {"1", "2"}:
        raise TableError(f"the table has round values other than 1 and 2: {sorted(rounds - {'1', '2'})}")
    return {int(x) for x in rounds}


def load_round(path, plan_path, rnd, names):
    """Read the rows of one round and check them against the plan. Stops on any mismatch."""
    table_rounds(path)
    planned = plan_rows(plan_path, rnd)
    want = {(t, b, s): n for _, t, b, s, n in planned}
    rows, seen = [], set()
    for line, r in enumerate(read_table(path, TABLE_COLS), start=2):
        if int(r["round"]) != rnd:
            continue
        key = (r["task"], int(r["block"]), int(r["slot"]))
        if key in seen:
            raise TableError(f"line {line}: duplicate row {key}")
        seen.add(key)
        if key not in want:
            raise TableError(f"line {line}: {key} is not in the plan")
        if r["endpoint"] != want[key]:
            raise TableError(f"line {line}: endpoint {r['endpoint']!r} but the plan has {want[key]!r} at {key}")
        if r["endpoint"] not in names:
            raise TableError(f"line {line}: endpoint {r['endpoint']!r} has no assignment")
        j = (r.get("judged") or "").strip()
        if j not in ("0", "1"):
            raise TableError(f"line {line}: judged must be 0 or 1")
        s = (r.get("success") or "").strip()
        if j == "1" and s not in ("0", "1"):
            raise TableError(f"line {line}: judged episode needs success 0 or 1")
        if j == "0" and s != "":
            raise TableError(f"line {line}: missing episode must have a blank success")
        v = (r.get("video") or "").strip()
        if v not in ("", "0", "1") or (v == "1" and j != "1"):
            raise TableError(f"line {line}: video must be 0, 1 or blank, and 1 only for a judged episode")
        t = (r.get("time_s") or "").strip()
        time_s = float(t) if t else None
        if time_s is not None and (s != "1" or not 0 < time_s <= CAP_S):
            raise TableError(f"line {line}: time_s only for successes, within 0..{CAP_S}")
        row = {
            "round": rnd, "task": key[0], "block": key[1], "slot": key[2], "endpoint": r["endpoint"],
            "arm": names[r["endpoint"]], "judged": int(j), "success": int(s) if s else None,
            "video": int(v == "1"),
            "step": opt_int(r, "step", 0, 4, line), "step2": opt_int(r, "step2", 0, 4, line),
            "time_s": time_s, "run_index": opt_int(r, "run_index", 1, 10 ** 6, line),
            "attempts": opt_int(r, "attempts", 0, 10 ** 6, line),
        }
        if row["step"] is not None and not row["video"]:
            raise TableError(f"line {line}: a step grade needs video 1")
        if row["step2"] is not None and row["step"] is None:
            raise TableError(f"line {line}: a second grade needs a first grade")
        if row["judged"] and row["attempts"] == 0:
            raise TableError(f"line {line}: an episode with an outcome has at least one attempt")
        if row["run_index"] is not None and not row["judged"]:
            raise TableError(f"line {line}: run_index is for an episode with an outcome")
        rows.append(row)
    missing = set(want) - seen
    if missing:
        raise TableError(f"round {rnd}: {len(missing)} planned episodes have no row, e.g. {sorted(missing)[0]}")
    for t in TASKS:  # a run position cannot repeat, or lie beyond the number of recorded attempts of the task
        mine = [r for r in rows if r["task"] == t]
        idx = [r["run_index"] for r in mine if r["run_index"] is not None]
        if len(set(idx)) != len(idx):
            raise TableError(f"round {rnd}: {t}: run_index values repeat")
        if idx and any(r["attempts"] is None for r in mine):
            raise TableError(f"round {rnd}: {t}: a table with run_index needs attempts in every row")
        if idx and max(idx) > sum(r["attempts"] for r in mine):
            raise TableError(f"round {rnd}: {t}: a run_index is larger than the number of recorded attempts")
    return rows


def judged(rows):
    return [r for r in rows if r["judged"] == 1]


def blocks(rows):
    out = defaultdict(dict)
    for r in judged(rows):
        cell = out[(r["task"], r["block"])]
        if r["arm"] in cell:
            raise TableError(f"{r['task']} block {r['block']} holds arm {r['arm']} twice")
        cell[r["arm"]] = r
    return out


def pairs(rows, a, b, field="success"):
    out = []
    for (task, _), arms in sorted(blocks(rows).items()):
        if a in arms and b in arms and arms[a][field] is not None and arms[b][field] is not None:
            out.append((task, arms[a][field] - arms[b][field]))
    return out


def compare(rows, a, b):
    prs = pairs(rows, a, b)
    ds = [d for _, d in prs]
    pos, neg = sum(d > 0 for d in ds), sum(d < 0 for d in ds)
    res = {"a": a, "b": b, "pairs": len(ds), "pos": pos, "neg": neg,
           "by_task": {t: sum(task == t for task, _ in prs) for t in TASKS if any(task == t for task, _ in prs)},
           "mean_diff": sum(ds) / len(ds) if ds else float("nan"),
           "boot": boot_ci_pairs(prs) if ds else (float("nan"),) * 2,
           "share": pos / (pos + neg) if pos + neg else float("nan"),
           "share_ci": clopper_pearson(pos, pos + neg),
           "p": exact_sign_test(pos, neg)}
    res["rejected"] = res["pairs"] > 0 and res["p"] < ALPHA
    res["direction"] = "ahead" if pos > neg else "behind" if neg > pos else "even"
    sp = pairs(rows, a, b, "step")
    if sp:
        sd = [d for _, d in sp]
        res.update(step_pairs=len(sd), step_diff=sum(sd) / len(sd), step_boot=boot_ci_pairs(sp),
                   step_p=signflip_exact(sd))
    return res


# ---------- conditional logit ----------

def solve(a, y):
    n = len(a)
    m = [row[:] + [y[i]] for i, row in enumerate(a)]
    for c in range(n):
        p = max(range(c, n), key=lambda i: abs(m[i][c]))
        if abs(m[p][c]) < 1e-12:
            raise ValueError("singular")
        m[c], m[p] = m[p], m[c]
        for i in range(n):
            if i != c:
                f = m[i][c] / m[c][c]
                m[i] = [vi - f * vc for vi, vc in zip(m[i], m[c])]
    return [m[i][n] / m[i][i] for i in range(n)]


def clogit(rows, slot=None):
    """Logit P(success) = arm effect (droid = 0) + block offset; offsets removed by conditioning on each
    block's number of successes. Blocks with at least two judged episodes and mixed outcomes contribute.
    slot: None, "common" (one effect for slot 2 and one for slot 3) or "task" (those two effects for each task)."""
    tasks = sorted({r["task"] for r in rows})
    names = ["polaris", "mix"]
    if slot == "common":
        names += ["slot2", "slot3"]
    elif slot == "task":
        names += [f"{t}:slot{s}" for t in tasks for s in (2, 3)]

    def x(r):
        v = [float(r["arm"] == "polaris"), float(r["arm"] == "mix")]
        if slot == "common":
            v += [float(r["slot"] == 2), float(r["slot"] == 3)]
        elif slot == "task":
            v += [float(r["task"] == t and r["slot"] == s) for t in tasks for s in (2, 3)]
        return v

    data = []
    for _, arms in sorted(blocks(rows).items()):
        units = list(arms.values())
        k = sum(u["success"] for u in units)
        if len(units) < 2 or k in (0, len(units)):
            continue
        data.append(([x(u) for u in units], [i for i, u in enumerate(units) if u["success"] == 1],
                     list(itertools.combinations(range(len(units)), k))))
    p = len(names)
    if not data:
        return {"estimable": False, "reason": "no block with mixed outcomes", "blocks_used": 0}
    beta = [0.0] * p
    for _ in range(100):
        g = [0.0] * p
        h = [[0.0] * p for _ in range(p)]
        for xs, obs, sets in data:
            xt = [[sum(xs[i][j] for i in t) for j in range(p)] for t in sets]
            eta = [sum(v * bj for v, bj in zip(row, beta)) for row in xt]
            mx = max(eta)
            w = [math.exp(e - mx) for e in eta]
            sw = sum(w)
            w = [wi / sw for wi in w]
            mean = [sum(w[t] * xt[t][j] for t in range(len(sets))) for j in range(p)]
            xo = [sum(xs[i][j] for i in obs) for j in range(p)]
            for j in range(p):
                g[j] += xo[j] - mean[j]
                for l in range(p):
                    h[j][l] += sum(w[t] * (xt[t][j] - mean[j]) * (xt[t][l] - mean[l]) for t in range(len(sets)))
        try:
            step = solve(h, g)
        except ValueError:
            return {"estimable": False, "reason": "singular information matrix", "blocks_used": len(data)}
        beta = [b + s for b, s in zip(beta, step)]
        if max(abs(b) for b in beta) > 15:
            return {"estimable": False, "reason": "estimates diverge (separation)", "blocks_used": len(data)}
        if max(abs(s) for s in step) < 1e-9:
            break
    else:
        return {"estimable": False, "reason": "no convergence in 100 steps", "blocks_used": len(data)}
    try:
        cov = [solve(h, [1.0 if i == j else 0.0 for i in range(p)]) for j in range(p)]
    except ValueError:
        return {"estimable": False, "reason": "singular information matrix", "blocks_used": len(data)}
    return {"estimable": True, "blocks_used": len(data),
            "coef": {n: (beta[j], math.sqrt(cov[j][j])) for j, n in enumerate(names)}}


# ---------- report ----------

def pct_ci(ci):
    return f"[{ci[0] * 100:+.1f}, {ci[1] * 100:+.1f}]"


def fmt_p(p):
    return "< 0.0001" if p < 0.0001 else f"{p:.4f}"


def show(res, label, note=""):
    """A comparison with its exact test."""
    if res["pairs"] == 0:
        print(f"  {label} {res['a']} vs {res['b']}: not estimable, no block has an outcome for both arms")
        return
    print(f"  {label} {res['a']} vs {res['b']}: pairs {res['pairs']}, discordant {res['pos']} vs {res['neg']}, "
          f"exact p {fmt_p(res['p'])}{note}")
    if res["pos"] + res["neg"] == 0:
        print("    no discordant pairs: the share of discordant pairs is not defined")
    else:
        print(f"    share of discordant pairs won by {res['a']} {res['share']:.4f} "
              f"[{res['share_ci'][0]:.4f}, {res['share_ci'][1]:.4f}] (exact; agrees with the test)")
    print(f"    mean paired difference {res['mean_diff'] * 100:+.1f} pts, bootstrap {pct_ci(res['boot'])} (descriptive); "
          f"pairs by task: {', '.join(f'{t} {n}' for t, n in res['by_task'].items())}")
    if "step_pairs" in res:
        print(f"    step score: pairs {res['step_pairs']}, mean difference {res['step_diff']:+.2f} "
              f"[{res['step_boot'][0]:+.2f}, {res['step_boot'][1]:+.2f}], exact sign-flip p {fmt_p(res['step_p'])}")


def show_untested(res, label):
    """A comparison whose test is closed by the fixed sequence: no p-value, no exact interval, no discordant counts."""
    if res["pairs"] == 0:
        print(f"  {label} {res['a']} vs {res['b']}: no pairs")
        return
    print(f"  {label} {res['a']} vs {res['b']} (not tested): pairs {res['pairs']}, mean paired difference "
          f"{res['mean_diff'] * 100:+.1f} pts, bootstrap {pct_ci(res['boot'])} (descriptive); "
          f"pairs by task: {', '.join(f'{t} {n}' for t, n in res['by_task'].items())}")


def round2_rule(h1, h2):
    """Section 7. H1 not rejected: H1 again. H1 rejected in either direction and H2 not rejected: H2. Else none.
    A hypothesis with no pairs is not estimable and gives no second round."""
    if h1.get("pairs", 1) == 0:
        return None
    if not h1["rejected"]:
        return ("mix", "droid", "H1")
    if h2 is not None and h2.get("pairs", 1) > 0 and not h2["rejected"]:
        return ("mix", "polaris", "H2")
    return None


def primary(rows, tag="", gate=True):
    """The fixed sequence. Returns (h1, h2 or None); h2 is computed only when the gate is open: H1 is rejected
    here and `gate` is true (for the sensitivity analysis, `gate` is whether the primary analysis rejected H1)."""
    h1 = compare(rows, "mix", "droid")
    if h1["pairs"] == 0:
        print(f"  H1{tag}: not estimable, no block has an outcome for both mix and droid")
        print(f"  H2{tag} not tested")
        return h1, None
    show(h1, "H1" + tag)
    print(f"  H1{tag} {'REJECTED, mix ' + h1['direction'] if h1['rejected'] else 'not rejected'} at {ALPHA}")
    if not (h1["rejected"] and gate):
        print(f"  H2{tag} not tested")
        return h1, None
    h2 = compare(rows, "mix", "polaris")
    if h2["pairs"] == 0:
        print(f"  H2{tag}: not estimable, no block has an outcome for both mix and polaris")
    else:
        show(h2, "H2" + tag)
        print(f"  H2{tag} {'REJECTED, mix ' + h2['direction'] if h2['rejected'] else 'not rejected'} at {ALPHA}")
    return h1, h2


def validate_grading(rows):
    """Both gradings must be complete before any result is printed: every coded episode has a first grade, and
    the episodes with a second grade are exactly the registered draw."""
    coded = [r for r in judged(rows) if r["video"]]
    graded = [r for r in coded if r["step"] is not None]
    if len(graded) != len(coded):
        raise TableError(f"first grading is not complete: {len(graded)} of {len(coded)} coded episodes have a step")
    two = {(r["task"], r["block"], r["slot"]) for r in coded if r["step2"] is not None}
    if two != set(regrade_from(rows)):
        raise TableError("the episodes with a second grade are not the registered draw of the second grading")


def grading_checks(rows):
    js = judged(rows)
    graded = [r for r in js if r["video"]]
    print("\nGRADING CHECKS")
    print(f"  judged episodes {len(js)}, coded and graded {len(graded)}, without video {len(js) - len(graded)}")
    if not graded:
        return
    dis = [r for r in graded if (r["step"] == 4) != (r["success"] == 1)]
    print(f"  step 4 vs the primary outcome: {len(dis)} of {len(graded)} graded episodes disagree")
    two = [r for r in graded if r["step2"] is not None]
    a, b = [r["step"] for r in two], [r["step2"] for r in two]
    print(f"  second grading by the same grader (repeatability): {len(two)} episodes, exact agreement "
          f"{sum(x == y for x, y in zip(a, b))}/{len(two)}, linearly weighted kappa {weighted_kappa(a, b):.2f}")


def clean_blocks(rows):
    """The blocks that ran as planned: every episode of the block has an outcome from its only attempt, and
    those attempts are consecutive among all recorded attempts of the task, in the planned slot order.
    None if the table lacks run_index or attempts for a judged episode."""
    if any(r["run_index"] is None or r["attempts"] is None for r in judged(rows)):
        return None
    size = max(r["slot"] for r in rows)
    keep = set()
    for key, arms in blocks(rows).items():
        rs = sorted(arms.values(), key=lambda r: r["slot"])
        if len(rs) == size and all(r["attempts"] == 1 for r in rs) and \
                all(r["run_index"] == rs[0]["run_index"] + i for i, r in enumerate(rs)):
            keep.add(key)
    return keep


def round1(rows):
    js = judged(rows)
    print(f"== round 1 ==\nepisodes planned {len(rows)}, with an outcome {len(js)}, missing {len(rows) - len(js)}")
    for r in rows:
        if not r["judged"]:
            print(f"  missing: {r['task']} block {r['block']} slot {r['slot']} {r['arm']}")
    print("\nsuccess by task and arm (Wilson 95%)")
    for t in sorted({r["task"] for r in rows}) + ["ALL"]:
        cells = []
        for a in ARMS:
            sel = [r for r in js if r["arm"] == a and t in ("ALL", r["task"])]
            k, n = sum(r["success"] for r in sel), len(sel)
            lo, hi = wilson(k, n)
            cells.append(f"{a} {k}/{n} [{lo * 100:.0f}, {hi * 100:.0f}]" if n else f"{a} 0/0 [NA]")
        print(f"  {t:<18} " + " | ".join(cells))
    print("\nPRIMARY (fixed sequence: H2 is tested only if H1 is rejected)")
    h1, h2 = primary(rows)
    rule = round2_rule(h1, h2)
    print("  pre-registered next step: " + (f"round 2 = {rule[0]} vs {rule[1]} only, primary {rule[2]}" if rule
                                            else "no round 2"))

    print("\nSECONDARY (no multiplicity correction; exploratory)")
    if h2 is None:
        show_untested(compare(rows, "mix", "polaris"), "mix-polaris")
    show(compare(rows, "polaris", "droid"), "S1")
    size = max(r["slot"] for r in rows)
    for slot, name in ((None, ""), ("common", " + slot"), ("task", " + slot within task")):
        cl = clogit(rows, slot)
        label = "S3 conditional logit, arm + block" + name
        if not cl["estimable"]:
            print(f"  {label}: not estimable ({cl['reason']}), blocks used {cl['blocks_used']}")
            continue
        parts = [f"{n} {b:+.2f} [{b - Z95 * se:+.2f}, {b + Z95 * se:+.2f}]" for n, (b, se) in cl["coef"].items()]
        print(f"  {label}, log-odds vs droid, Wald 95% (approximate), blocks used {cl['blocks_used']}: "
              + "; ".join(parts))
    n_arm = {a: sum(r["arm"] == a for r in js) for a in ARMS}
    if all(n_arm.values()):
        rates = {a: sum(r["success"] for r in js if r["arm"] == a) / n_arm[a] for a in ARMS}
        order = sorted(ARMS, key=lambda a: rates[a])
        strict = len({rates[a] for a in ARMS}) == 3
        text = " < ".join(order) if strict else ", ".join(f"{a} {rates[a] * 100:.1f}%" for a in order) + " (with ties)"
        print(f"  S4 observed order of pooled success, lowest first: {text}; matches the simulator order: "
              f"{'yes' if strict and tuple(order) == SIM_ORDER else 'no'} (descriptive)")
    else:
        print("  S4 observed order of pooled success: not available, an arm has no judged episode")
    print("  S5 success by position within the block, all arms together (descriptive, not a test):")
    for t, cells in by_slot(js, TASKS, size).items():
        print(f"    {t:<18} " + ", ".join(f"slot {s} {k}/{n}" for s, (k, n) in cells.items()))
    print("  S5 number of scheduled episodes of each arm in slots 1, 2, 3 (the design, not an outcome):")
    for t in list(TASKS) + ["ALL"]:
        cells = [f"{a} " + ", ".join(str(sum(r["arm"] == a and r["slot"] == s and t in ("ALL", r["task"])
                                              for r in rows)) for s in range(1, size + 1)) for a in ARMS]
        print(f"    {t:<18} " + " | ".join(cells))

    spoon = [r for r in js if r["task"] == "put-spoon-in-mug"]
    if spoon:
        cnt = {a: (sum(r["success"] for r in spoon if r["arm"] == a), sum(r["arm"] == a for r in spoon)) for a in ARMS}
        text = ", ".join(f"{a} {k}/{n}" for a, (k, n) in cnt.items())
        if len({n for _, n in cnt.values()}) != 1:
            print(f"  E1 put-spoon-in-mug successes {text}; the arms have unequal numbers of judged episodes, "
                  f"so no weakest arm is named")
        else:
            low = min(k for k, _ in cnt.values())
            weakest = [a for a in ARMS if cnt[a][0] == low]
            print(f"  E1 put-spoon-in-mug successes {text}; weakest: "
                  f"{weakest[0] if len(weakest) == 1 else 'tie of ' + ', '.join(weakest)}")
    wins = [r for r in js if r["success"] == 1]
    untimed = sum(r["time_s"] is None for r in wins)
    if not wins:
        print("  E2 time to success: no successes")
    elif untimed:
        print(f"  E2 time to success: not reported, {untimed} of {len(wins)} successes have no time")
    else:
        print("  E2 time to success (failures censored at 90 s):")
        for a in ARMS:
            sel = [r for r in js if r["arm"] == a]
            ts = sorted(r["time_s"] for r in sel if r["success"] == 1)
            n = len(sel)
            med = next((t for i, t in enumerate(ts, 1) if i / n >= 0.5), None) if n else None
            by = ", ".join(f"by {c} s {sum(t <= c for t in ts)}/{n}" for c in (30, 60, 90))
            print(f"    {a}: median {'not reached' if med is None else f'{med:.1f} s'}; {by}")

    grading_checks(rows)

    print("\nRUN ORDER CHECK")
    keep = clean_blocks(rows)
    if keep is None:
        print("  not available: the table has no run_index or attempts for some judged episode; "
              "the sensitivity analysis was not run")
    else:
        total = len({(r["task"], r["block"]) for r in rows})
        repeats = sum(r["attempts"] is not None and r["attempts"] > 1 for r in rows)
        print(f"  blocks that ran as planned {len(keep)} of {total}; scheduled episodes with more than one attempt "
              f"{repeats}")
        if len(keep) == total:
            print("  every block ran as planned: the sensitivity analysis equals the primary analysis")
        else:
            print("  sensitivity only, never a basis for a claim: the fixed sequence on the blocks that ran as "
                  "planned (H2' is shown only if H1 is rejected both above and here)")
            primary([r for r in rows if (r["task"], r["block"]) in keep], tag="'", gate=h1["rejected"])
    return rule


def round2(rows, rule):
    print("\n== round 2 ==")
    if rule is None:
        raise TableError("round 1 gives no round 2, but the table has round-2 rows")
    a, b, name = rule
    present = {r["arm"] for r in rows}
    if present != {a, b}:
        raise TableError(f"round 2 must compare {a} and {b}, the table has {sorted(present)}")
    js = judged(rows)
    print(f"episodes planned {len(rows)}, with an outcome {len(js)}, missing {len(rows) - len(js)}")
    res = compare(rows, a, b)
    if res["pairs"] == 0:
        print(f"  {name} in round 2: not estimable, no block has an outcome for both arms")
        return
    show(res, name)
    print(f"  {name} in round 2 {'REJECTED, ' + a + ' ' + res['direction'] if res['rejected'] else 'not rejected'} "
          f"at {ALPHA} (round 2 on its own; see section 7 for the error rate across rounds)")


# ---------- commands ----------

def cmd_template(args):
    w = csv.writer(sys.stdout)
    w.writerow(TABLE_COLS)
    for rnd, t, b, s, n in plan_rows(args.plan, args.round):
        w.writerow([rnd, t, b, s, n] + [""] * (len(TABLE_COLS) - 5))


def check_plan_hash(path, want, label):
    got = plan_sha256(path)
    if not want:
        raise TableError(f"the analysis needs {label}: the canonical SHA-256 of the plan in the Filing record")
    if got != want.lower():
        raise TableError(f"{label} does not match the plan file (its canonical SHA-256 is {got})")
    return got


def check_outcomes(table, frozen, want_sha, rnd=1):
    """The analysed rows of a round must be the frozen table of outcomes; in round 1 the grades may be added."""
    if not frozen or not want_sha:
        raise TableError(f"round {rnd} needs the table of outcomes that was frozen before grading, and its "
                         f"published SHA-256")
    got = sha256_file(frozen)
    if got != want_sha.lower():
        raise TableError(f"the frozen table of round {rnd} does not have the published SHA-256 (it has {got})")
    keep = [c for c in TABLE_COLS if rnd != 1 or c not in ("step", "step2")]
    a = [[r[c] for c in keep] for r in read_table(table, TABLE_COLS) if r["round"].strip() == str(rnd)]
    b = [[r[c] for c in keep] for r in read_table(frozen, TABLE_COLS)]
    if a != b:
        raise TableError(f"round {rnd}: the table differs from the frozen table of outcomes"
                         + (" in more than the grades" if rnd == 1 else ""))
    return got


def check_grades(table, col, sheet, key, key_sha):
    """The grades of one grading in the table must be exactly the grades of the score sheet it is given, placed by
    the key; the key must have its published SHA-256. The sheet must hold the key's codes, order and tasks row by
    row, each with a step from 0 to 4; the key must name each code and each coded episode of the table once, under
    the table's endpoint name. That the sheet is the one the grader committed is checked by a reader against the
    public commit, not here; the key's episode ids and paths are checked against the manifest by blind_coding.py
    merge."""
    if not (sheet and key and key_sha):
        raise TableError(f"the analysis needs the score sheet and the key of each grading, and the key's "
                         f"published SHA-256 ({col})")
    got = sha256_file(key)
    if got != key_sha.lower():
        raise TableError(f"the key for {col} does not have the published SHA-256 (it has {got})")
    keys = read_table(key, KEY_COLS)
    slots = [(k["task"], k["block"], k["slot"]) for k in keys]
    if len({k["code"] for k in keys}) != len(keys) or len(set(slots)) != len(keys):
        raise TableError(f"{key}: the key names a code or an episode twice")
    if any(not k["order"].isdigit() for k in keys):
        raise TableError(f"{key}: the key has an order that is not a number")
    rows = read_table(sheet, SHEET_COLS)
    issued = sorted(((k["code"], k["order"], k["task"]) for k in keys), key=lambda x: int(x[1]))
    if [(r["code"], r["order"], r["task"]) for r in rows] != issued:
        raise TableError(f"{sheet}: its codes, order or tasks are not those of the key, row by row")
    grades = {r["code"]: r["step"].strip() for r in rows}
    if any(g not in ("0", "1", "2", "3", "4") for g in grades.values()):
        raise TableError(f"{sheet}: a step is missing or is not a number from 0 to 4")
    first = [r for r in read_table(table, TABLE_COLS) if r["round"].strip() == "1"]
    coded = {(r["task"], r["block"], r["slot"]): r["endpoint"] for r in first if r["video"].strip() == "1"}
    if any(coded.get(slot) != k["endpoint"] for slot, k in zip(slots, keys)):
        raise TableError(f"{key}: the key names an episode that the table does not hold as coded under that name")
    want = {slot: grades[k["code"]] for slot, k in zip(slots, keys)}
    have = {(r["task"], r["block"], r["slot"]): r[col].strip() for r in first if r[col].strip() != ""}
    if want != have:
        raise TableError(f"the {col} grades of the table are not the grades of the score sheet that was given")
    return got


def cmd_planhash(args):
    plan_rows(args.plan, args.round)
    print(plan_sha256(args.plan))


def cmd_analyse(args, commitment=None, plan_sha=None):
    """Every input is checked before any result is printed, for both rounds."""
    commitment = commitment or MAP_COMMITMENT
    rounds = table_rounds(args.table)
    sha1 = check_plan_hash(args.plan1, args.plan1_sha256, "--plan1-sha256")
    planned = plan_rows(args.plan1, 1)
    m = load_map(args.map, args.salt, commitment, planned)
    n = check_filed_plan(args.filed_plan, m, plan_sha or PLAN_SHA256)
    frozen = check_outcomes(args.table, args.outcomes, args.outcomes_sha256)
    k1 = check_grades(args.table, "step", args.sheet, args.key, args.key_sha256)
    k2 = check_grades(args.table, "step2", args.resheet, args.rekey, args.rekey_sha256)
    rows = load_round(args.table, args.plan1, 1, m)
    validate_grading(rows)
    head = [f"plan of round 1: canonical sha256 {sha1}"]
    head += [f"  scene of {task}: camera side {', '.join(sides)}; different clutter sets over its entries {sets}"
             for task, (sides, sets) in plan_scene(args.plan1).items()]
    head += [f"assignment of round 1: {len(m)} endpoint names, matches the registered commitment {commitment}",
             f"filed plan file: registered sha256 {plan_sha or PLAN_SHA256}; all {n} endpoints point to the image "
             f"of their arm",
             f"table of outcomes frozen before grading: sha256 {frozen}; the analysed table adds only the grades",
             f"grades: equal to the score sheets that were given, placed by the keys (sha256 {k1} and {k2}); that these "
             f"are the committed sheets is checked against the public commits, not here"]
    body = io.StringIO()
    with contextlib.redirect_stdout(body):
        rule = round1(rows)
    tail = io.StringIO()
    if 2 in rounds:
        if not (args.plan2 and args.map2 and args.commit2 and args.filed_plan2 and args.filed_plan2_sha256):
            raise TableError("round-2 rows need --plan2, --plan2-sha256, --map2, --salt2, --commit2, --filed-plan2, "
                             "--filed-plan2-sha256, --outcomes2 and --outcomes2-sha256")
        if rule is None:
            raise TableError("round 1 gives no round 2, but the table has round-2 rows")
        sha2 = check_plan_hash(args.plan2, args.plan2_sha256, "--plan2-sha256")
        m2 = load_map(args.map2, args.salt2, args.commit2.lower(), plan_rows(args.plan2, 2), arms=rule[:2])
        n2 = check_filed_plan(args.filed_plan2, m2, args.filed_plan2_sha256)
        frozen2 = check_outcomes(args.table, args.outcomes2, args.outcomes2_sha256, rnd=2)
        rows2 = load_round(args.table, args.plan2, 2, m2)
        if any(r["video"] or r["step"] is not None for r in rows2):
            raise TableError("round 2 has no step grading in this script")
        with contextlib.redirect_stdout(tail):
            print(f"\nplan of round 2: canonical sha256 {sha2}; assignment matches the commitment "
                  f"{args.commit2.lower()}; filed plan file sha256 {args.filed_plan2_sha256.lower()}, all {n2} "
                  f"endpoints point to the image of their arm; frozen table of outcomes sha256 {frozen2} "
                  f"(compare the four hashes with Deviations and the Filing record)")
            round2(rows2, rule)
    print("\n".join(head))
    print(body.getvalue() + tail.getvalue(), end="")


def regrade_from(rows, k=REGRADE_K):
    """The episodes to grade twice: a fixed-seed sample without replacement of the coded episodes of round 1,
    taken from the list sorted by task (in the order of TASKS), block and slot. All of them if there are fewer
    than k."""
    pool = sorted((r for r in judged(rows) if r["video"]),
                  key=lambda r: (TASKS.index(r["task"]), r["block"], r["slot"]))
    pick = random.Random(SEED).sample(pool, min(k, len(pool)))
    return sorted((r["task"], r["block"], r["slot"]) for r in pick)


def regrade_pick(table, plan):
    return regrade_from(load_round(table, plan, 1, plan_names(plan)))


def cmd_regrade(args):
    for task, block, slot in regrade_pick(args.table, args.plan1):
        print(f"{task},{block},{slot}")


def power_pair(n, pa, pb, p11=None):
    """Exact power of the paired test with n independent blocks; p11 is P(both succeed), default independence."""
    p11 = pa * pb if p11 is None else p11
    p10, p01 = pa - p11, pb - p11
    pd = p10 + p01
    if pd <= 0:
        return 0.0
    q, tot = p10 / pd, 0.0
    for d in range(n + 1):
        w = math.comb(n, d) * pd ** d * (1 - pd) ** (n - d)
        tot += w * sum(math.comb(d, i) * q ** i * (1 - q) ** (d - i)
                       for i in range(d + 1) if exact_sign_test(i, d - i) < ALPHA)
    return tot


def power_sequence(n, rates):
    """Exact P(reject H1) and P(reject H1 and H2) with n independent blocks and independent arms within a block."""
    m, d, p = rates["mix"], rates["droid"], rates["polaris"]
    cats = Counter()  # (change in mix-droid wins, losses, mix-polaris wins, losses) of one block
    for ym, yd, yp in itertools.product((0, 1), repeat=3):
        w = (m if ym else 1 - m) * (d if yd else 1 - d) * (p if yp else 1 - p)
        cats[(int(ym > yd), int(yd > ym), int(ym > yp), int(yp > ym))] += w
    dist = {(0, 0, 0, 0): 1.0}
    for _ in range(n):
        nxt = defaultdict(float)
        for s, w in dist.items():
            for c, wc in cats.items():
                nxt[(s[0] + c[0], s[1] + c[1], s[2] + c[2], s[3] + c[3])] += w * wc
        dist = nxt
    rej = {}

    def r(a, b):
        if (a, b) not in rej:
            rej[(a, b)] = exact_sign_test(a, b) < ALPHA
        return rej[(a, b)]

    h1 = sum(w for s, w in dist.items() if r(s[0], s[1]))
    both = sum(w for s, w in dist.items() if r(s[0], s[1]) and r(s[2], s[3]))
    return h1, both


def cmd_power(args):
    print("two arms, outcomes independent within a block (exact power of one paired test)")
    for n in (30, 45):
        for pa, pb in ((0.57, 0.43), (0.60, 0.40), (0.65, 0.35), (0.68, 0.32)):
            print(f"  pairs {n}: {pa:.2f} vs {pb:.2f} (gap {round((pa - pb) * 100)} pts) power "
                  f"{power_pair(n, pa, pb):.4f}")
    p1, p12 = power_sequence(30, SIM_RATES)
    print(f"simulator rates {', '.join(f'{a} {v:.3f}' for a, v in SIM_RATES.items())}, 30 blocks, arms independent: "
          f"P(reject H1) {p1:.4f}, P(reject H1 and H2) {p12:.4f}")
    pa, pb = SIM_RATES["mix"], SIM_RATES["polaris"]
    print(f"mix vs polaris alone at the simulator rates, 30 pairs: power {power_pair(30, pa, pb):.4f} with "
          f"independent outcomes, {power_pair(30, pa, pb, min(pa, pb)):.4f} with the largest possible positive "
          f"association")


# ---------- self-test ----------

def synthetic_plan(rnd, rng):
    n_blocks, size = ROUND_SHAPE[rnd]
    tasks = []
    for t in TASKS:
        for b in range(1, n_blocks + 1):
            names = [f"{TASK_LETTER[t]}{b:02d}-{i}" for i in range(1, size + 1)]
            if rnd == 2:
                names = ["r2" + n for n in names]
            tasks.append({"task_id": t, "endpoints": [{"name": n, "episodes": 1, "cap_per_episode_sec": None,
                                                        "policy_preset": None} for n in names],
                          "cap_per_episode_sec": PLAN_CAP_S, "policy_preset": PLAN_PRESET,
                          "start_pose": PLAN_START, "camera_vantage": PLAN_VANTAGE,
                          "clutter": {"count_min": PLAN_CLUTTER[0], "count_max": PLAN_CLUTTER[1]},
                          "external_cameras": {"side": "left"}, "clutter_objects": ["Pen", "Magazine", "Mug", "Plum"],
                          "episode_order": rng.sample(names, size)})
    return {"episodes_total": sum(len(t["endpoints"]) for t in tasks), "rig_shape": PLAN_RIG, "tasks": tasks}


def expect_error(fn, *a, **k):
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            fn(*a, **k)
    except TableError:
        return
    raise AssertionError(f"{fn.__name__} accepted an invalid input")


def selftest(args=None):
    assert abs(exact_sign_test(8, 1) - 2 * (1 + 9) / 512) < 1e-12
    assert exact_sign_test(0, 0) == 1.0 and exact_sign_test(5, 0) > ALPHA  # five discordant pairs can never reject
    assert exact_sign_test(6, 0) == 0.03125
    for n in range(1, 46):  # the exact interval for the discordant share agrees with the test
        for k in range(n + 1):
            lo, hi = clopper_pearson(k, n)
            assert (exact_sign_test(k, n - k) < ALPHA) == (not lo <= 0.5 <= hi), (k, n)
    lo, hi = wilson(5, 10)
    assert abs(lo - 0.2366) < 1e-3 and abs(hi - 0.7634) < 1e-3
    assert abs(signflip_exact([1, 1, 1, 1, 1]) - 2 / 32) < 1e-12
    assert abs(signflip_exact([2, -1, 1]) - 6 / 8) < 1e-12  # sums 2,0,4,2,-2,-4,0,-2
    assert abs(weighted_kappa([0, 1, 2, 3, 4], [0, 1, 2, 3, 4]) - 1) < 1e-12
    assert fmt_p(0.00001) == "< 0.0001" and fmt_p(0.0312) == "0.0312"
    h = lambda rej, d, n=30: {"rejected": rej, "direction": d, "pairs": n}  # the section 7 table, every outcome
    assert round2_rule(h(False, "ahead"), None) == ("mix", "droid", "H1")
    assert round2_rule(h(False, "behind"), None) == ("mix", "droid", "H1")
    for d1 in ("ahead", "behind"):
        assert round2_rule(h(True, d1), h(False, "ahead")) == ("mix", "polaris", "H2")
        assert round2_rule(h(True, d1), h(False, "even", 0)) is None  # H2 without pairs: no second round
        for d2 in ("ahead", "behind"):
            assert round2_rule(h(True, d1), h(True, d2)) is None
    assert round2_rule(h(False, "even", 0), None) is None  # H1 without pairs: no second round

    # exact power against values computed independently (outside reviews of 21 December 2026)
    for (n, pa, pb), want in {(30, .57, .43): .128872, (45, .57, .43): .192324, (30, .60, .40): .251003,
                              (45, .60, .40): .381479, (30, .65, .35): .546550, (45, .65, .35): .748232,
                              (30, .68, .32): .727686, (45, .68, .32): .898261}.items():
        assert abs(power_pair(n, pa, pb) - want) < 1e-6, (n, pa, pb, power_pair(n, pa, pb))
    p1, p12 = power_sequence(30, SIM_RATES)
    assert abs(p1 - 0.148278) < 1e-6 and abs(p12 - 0.030120) < 1e-6, (p1, p12)
    assert abs(p1 - power_pair(30, SIM_RATES["mix"], SIM_RATES["droid"])) < 1e-9

    r = random.Random(1)
    true = {"droid": 0.0, "polaris": 0.5, "mix": 1.2}
    rows = []
    for blk in range(4000):
        off = r.gauss(0, 1)
        for slot, arm in enumerate(r.sample(ARMS, 3), 1):
            p = 1 / (1 + math.exp(-(off + true[arm] - 0.3)))
            rows.append({"task": "t", "block": blk + 1, "slot": slot, "arm": arm, "judged": 1,
                         "success": int(r.random() < p)})
    cl = clogit(rows)
    assert abs(cl["coef"]["polaris"][0] - 0.5) < 0.15 and abs(cl["coef"]["mix"][0] - 1.2) < 0.15, cl
    assert set(clogit(rows[:600], "task")["coef"]) == {"polaris", "mix", "t:slot2", "t:slot3"}
    bs = by_slot(rows)  # position table: counts add up, and the pooled row equals the only task's row
    assert bs["ALL"] == bs["t"] and all(n == 4000 for _, n in bs["ALL"].values())
    assert sum(k for k, _ in bs["ALL"].values()) == sum(r["success"] for r in rows)
    tiny = [{"task": "x", "slot": 1, "success": 1}, {"task": "x", "slot": 2, "success": 0},
            {"task": "y", "slot": 1, "success": 1}, {"task": "y", "slot": 2, "success": 1}]
    assert by_slot(tiny) == {"x": {1: (1, 1), 2: (0, 1)}, "y": {1: (1, 1), 2: (1, 1)}, "ALL": {1: (2, 2), 2: (1, 2)}}
    assert by_slot(tiny, ("x", "z"), 3)["z"] == {1: (0, 0), 2: (0, 0), 3: (0, 0)}  # an empty cell stays in the table
    try:  # a block that holds an arm twice is refused, whatever the row order
        blocks(rows[:3] + [dict(rows[0])])
        raise AssertionError("a repeated arm in a block must stop the analysis")
    except TableError:
        pass

    rng = random.Random(7)
    with tempfile.TemporaryDirectory() as tmp:
        plan = synthetic_plan(1, rng)
        p1path = os.path.join(tmp, "plan1.json")
        json.dump({"status": "filed", "resolved": plan}, open(p1path, "w"))  # shaped like a filing answer
        bare = os.path.join(tmp, "plan1_bare.json")
        json.dump(plan, open(bare, "w"), indent=3)                           # the resolved part, laid out otherwise
        assert plan_sha256(p1path) == plan_sha256(bare)                      # the canonical hash is the same
        planned = plan_rows(p1path, 1)
        assert len(planned) == 90 and [n for *_, n in sorted(planned, key=lambda x: (TASKS.index(x[1]), x[2], x[4]))] \
            == round1_names()
        assert plan_scene(p1path) == {t: (["left"], 1) for t in TASKS}

        def changed(change):
            q = json.loads(json.dumps(plan))
            change(q)
            path = os.path.join(tmp, "changed.json")
            json.dump(q, open(path, "w"))
            return path
        for change in (
                lambda q: q["tasks"].pop(),                                             # a block is gone
                lambda q: q["tasks"][0].update(episode_order=["s01-1"] * 3),             # one name three times
                lambda q: q["tasks"][0]["endpoints"][0].update(episodes=2),             # two episodes for a name
                lambda q: q["tasks"][0]["endpoints"][0].pop("episodes"),                # no episode count
                lambda q: q["tasks"][0].update(task_id="other-task"),                   # a fourth task
                lambda q: q["tasks"][0].update(cap_per_episode_sec=120),                # another limit
                lambda q: q["tasks"][0].update(policy_preset="other"),                  # another preset
                lambda q: q["tasks"][0]["endpoints"][0].update(cap_per_episode_sec=600),  # a limit on one endpoint
                lambda q: q["tasks"][0]["endpoints"][0].update(policy_preset="other"),  # a preset on one endpoint
                lambda q: q["tasks"][0]["endpoints"][0].update(episodes=True),          # true is not one
                lambda q: q["tasks"][0].update(start_pose="other"),                     # another start pose
                lambda q: q["tasks"][0].update(camera_vantage="other"),                 # another vantage
                lambda q: q["tasks"][0].update(clutter={"count_min": 0, "count_max": 0}),  # no clutter
                lambda q: q["tasks"][0].update(clutter_objects=[]),                     # an empty resolved list
                lambda q: q["tasks"][0].update(clutter_objects=["Pen"] * 9),            # more objects than the range
                lambda q: q["tasks"][0].pop("clutter_objects"),                         # no resolved list
                lambda q: q.update(rig_shape="other"),                                  # another rig
                lambda q: q.update(episodes_total=89)):
            expect_error(plan_rows, changed(change), 1)
        assert plan_scene(changed(lambda q: q["tasks"][1]["clutter_objects"].reverse()))[TASKS[0]][1] == 1  # one set

        def rename(q):
            q["tasks"][0]["endpoints"][0]["name"] = "a"
            q["tasks"][0]["episode_order"] = ["a" if n == "s01-1" else n for n in q["tasks"][0]["episode_order"]]
        expect_error(plan_rows, changed(rename), 1)                                     # not the registered names
        dup = os.path.join(tmp, "dup.json")
        open(dup, "w").write('{"episodes_total": 89, ' + json.dumps(plan)[1:])          # a key twice
        expect_error(plan_rows, dup, 1)
        assert plan_rows(changed(lambda q: q["tasks"][0]["endpoints"].reverse()), 1) == planned  # listing order is free

        # assignment and commitment
        m = {}
        for i in range(0, 90, 3):
            m.update(zip(round1_names()[i:i + 3], rng.sample(ARMS, 3)))
        salt = "00" * 32
        text = ",".join(f"{n}={m[n]}" for n in round1_names())
        c0 = hashlib.sha256(bytes(32) + text.encode("ascii")).hexdigest()
        assert map_commitment(m, salt, round1_names()) == c0
        mpath = os.path.join(tmp, "map.json")
        json.dump(m, open(mpath, "w"))
        assert load_map(mpath, salt, c0, planned) == m
        assert map_commitment(m, "AB" * 32, round1_names()) == map_commitment(m, "ab" * 32, round1_names())
        json.dump({"mapping": m, "salt_hex": salt}, open(os.path.join(tmp, "map_private.json"), "w"))
        assert load_map(os.path.join(tmp, "map_private.json"), None, c0, planned) == m
        expect_error(load_map, None, salt, c0, planned)                               # no assignment: no analysis
        expect_error(load_map, mpath, None, c0, planned)                              # no salt
        expect_error(load_map, mpath, "01" * 32, c0, planned)                         # wrong salt
        expect_error(load_map, mpath, "zz", c0, planned)                              # malformed salt
        swapped = dict(m)
        swapped["s01-1"], swapped["s01-2"] = m["s01-2"], m["s01-1"]
        json.dump(swapped, open(os.path.join(tmp, "map_swapped.json"), "w"))
        expect_error(load_map, os.path.join(tmp, "map_swapped.json"), salt, c0, planned)   # another assignment
        twice = dict(m)
        twice["s01-1"] = twice["s01-2"]
        json.dump(twice, open(os.path.join(tmp, "map_twice.json"), "w"))
        expect_error(load_map, os.path.join(tmp, "map_twice.json"), salt, c0, planned)     # an arm twice in a block
        open(os.path.join(tmp, "map_dup.json"), "w").write('{"s01-1": "mix", "s01-1": "droid"}')
        expect_error(load_map, os.path.join(tmp, "map_dup.json"), salt, c0, planned)       # a key twice

        # the filed plan file: its hash, and every name's image
        line = '      - {{name: {}, kind: image, wire: websocket, image: "docker.io/x/y@{}"}}\n'
        def filed_file(name, mapping, extra=""):
            path = os.path.join(tmp, name)
            open(path, "w").write("# nonce: 00\n" + "".join(line.format(n, ARM_DIGEST[mapping[n]])
                                                            for n in round1_names()) + extra)
            return path, sha256_file(path)
        filed, fsha = filed_file("filed.yaml", m)
        assert check_filed_plan(filed, m, fsha) == 90
        expect_error(check_filed_plan, filed, m, "0" * 64)                            # not the recorded file
        expect_error(check_filed_plan, None, m, fsha)                                 # no file: no analysis
        fs, fs_sha = filed_file("filed_swapped.yaml", swapped)
        expect_error(check_filed_plan, fs, m, fs_sha)                                 # an image of another arm
        wrong = line.format("s01-1", ARM_DIGEST[swapped["s01-1"]]).rstrip("\n") + "  # " + \
            line.format("s01-1", ARM_DIGEST[m["s01-1"]]).strip() + "\n"
        tricky = os.path.join(tmp, "tricky.yaml")                                     # the right image only in a comment
        open(tricky, "w").write(wrong + "".join(line.format(n, ARM_DIGEST[m[n]]) for n in round1_names()[1:]))
        expect_error(check_filed_plan, tricky, m, sha256_file(tricky))

        # tables. By default every episode is judged, coded, graded, and the drawn ones graded twice.
        def write_table(path, outcome, extra=(), second="drawn", **cols):
            rows = []
            for rnd, t, b, s, n in planned:
                row = {"round": rnd, "task": t, "block": b, "slot": s, "endpoint": n, "judged": 1,
                       "success": outcome(m[n], t, b), "video": 1, "step": 4, "step2": "", "time_s": "",
                       "run_index": (b - 1) * 3 + s, "attempts": 1}
                row.update({k: v(row) if callable(v) else v for k, v in cols.items()})
                rows.append(row)
            if second == "drawn":
                drawn = set(regrade_from([dict(r, judged=int(r["judged"]), video=int(r["video"] or 0)) for r in rows]))
                for row in rows:
                    if (row["task"], row["block"], row["slot"]) in drawn:
                        row["step2"] = row["step"]
            with open(path, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=TABLE_COLS)
                w.writeheader()
                w.writerows(rows)
                w.writerows(extra)
            frozen = path + ".frozen"
            with open(frozen, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=TABLE_COLS)
                w.writeheader()
                w.writerows(dict(r, step="", step2="") for r in rows)
            for col, tag in (("step", "1"), ("step2", "2")):   # the score sheet and the key of each grading
                graded = [r for r in rows if str(r[col]) != ""]
                with open(f"{path}.sheet{tag}", "w", newline="") as f, open(f"{path}.key{tag}", "w", newline="") as g:
                    ws, wk = csv.DictWriter(f, fieldnames=SHEET_COLS), csv.DictWriter(g, fieldnames=KEY_COLS)
                    ws.writeheader()
                    wk.writeheader()
                    for i, r in enumerate(graded, start=1):
                        code = f"{tag}{i:07x}"
                        ws.writerow({"order": i, "code": code, "task": r["task"], "step": r[col], "note": ""})
                        wk.writerow({"code": code, "order": i, "task": r["task"], "block": r["block"],
                                     "slot": r["slot"], "endpoint": r["endpoint"], "uid": "u", "path": "p"})
            return frozen
        ns = argparse.Namespace
        def run(table, **over):
            a = dict(table=table, plan1=p1path, plan1_sha256=plan_sha256(p1path), map=mpath, salt=salt,
                     filed_plan=filed, outcomes=table + ".frozen", outcomes_sha256=sha256_file(table + ".frozen"),
                     sheet=table + ".sheet1", key=table + ".key1", key_sha256=sha256_file(table + ".key1"),
                     resheet=table + ".sheet2", rekey=table + ".key2", rekey_sha256=sha256_file(table + ".key2"),
                     plan2=None, plan2_sha256=None, map2=None, salt2=None, commit2=None, filed_plan2=None,
                     filed_plan2_sha256=None, outcomes2=None, outcomes2_sha256=None)
            a.update(over)
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                cmd_analyse(ns(**a), commitment=c0, plan_sha=fsha)
            return out.getvalue()
        t1 = os.path.join(tmp, "t1.csv")
        write_table(t1, lambda arm, t, b: int(arm != "droid"))
        out = run(t1)
        assert "H1 REJECTED, mix ahead" in out and "H2 not rejected" in out and "exact p 1.0000" in out
        assert "exact p < 0.0001" in out and "round 2 = mix vs polaris only, primary H2" in out
        assert "no discordant pairs" in out and "every block ran as planned" in out
        assert f"repeatability): {REGRADE_K} episodes" in out and "different clutter sets over its entries 1" in out
        # the gate: when H1 is not rejected, nothing of the mix-polaris test is printed
        t2 = os.path.join(tmp, "t2.csv")
        write_table(t2, lambda arm, t, b: int(arm == "mix" and b <= 1 or arm == "polaris" and b > 8))
        out = run(t2)
        assert "H1 not rejected" in out and "H2 not tested" in out and "round 2 = mix vs droid only" in out
        gated = [l for l in out.splitlines() if "polaris" in l and "mix" in l and "exact p" in l]
        assert not gated and "mix-polaris mix vs polaris (not tested)" in out, gated
        # binding: plan hash, filed plan, frozen outcomes, a round value that is not 1 or 2, a repeated column
        expect_error(run, t1, plan1_sha256="0" * 64)
        expect_error(run, t1, plan1_sha256=None)
        expect_error(run, t1, plan1_sha256=sha256_file(p1path))                 # the file hash is not the canonical one
        expect_error(run, t1, filed_plan=None)
        expect_error(run, t1, outcomes=None)
        expect_error(run, t1, outcomes_sha256="0" * 64)
        expect_error(run, t1, sheet=None)
        expect_error(run, t1, key_sha256="0" * 64)
        graded_other = os.path.join(tmp, "other.csv")                    # the same outcomes, other grades
        write_table(graded_other, lambda arm, t, b: int(arm != "droid"), step=0)
        expect_error(run, graded_other, sheet=t1 + ".sheet1", key=t1 + ".key1", key_sha256=sha256_file(t1 + ".key1"))
        expect_error(run, t1, resheet=graded_other + ".sheet2")          # a sheet of other codes

        def variant(src, name, change):                                  # a changed copy of a sheet or a key
            changed_rows = read_table(src)
            change(changed_rows)
            dst = os.path.join(tmp, name)
            with open(dst, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(changed_rows[0].keys()))
                w.writeheader()
                w.writerows(changed_rows)
            return dst
        expect_error(run, t1, sheet=variant(t1 + ".sheet1", "rev.sheet", lambda q: q.reverse()))  # rows in another order
        expect_error(run, t1, sheet=variant(t1 + ".sheet1", "task.sheet", lambda q: q[0].update(task="other")))
        expect_error(run, t1, sheet=variant(t1 + ".sheet1", "seven.sheet", lambda q: q[0].update(step="7")))
        for name, change in (("extra.key", lambda q: q.append(dict(q[0], code="fffffff0", order=str(len(q) + 1)))),
                             ("name.key", lambda q: q[0].update(endpoint="s99-9")),      # not the table's name
                             ("order.key", lambda q: q[0].update(order="x"))):
            other_key = variant(t1 + ".key1", name, change)
            expect_error(run, t1, key=other_key, key_sha256=sha256_file(other_key))
        wide = os.path.join(tmp, "wide.csv")
        open(wide, "w").write(open(t1).read().replace("\n", ",surplus\n", 2).replace(",surplus", "", 1))
        expect_error(read_table, wide, TABLE_COLS)                       # a row with a surplus field
        t3 = os.path.join(tmp, "t3.csv")
        frozen3 = write_table(t3, lambda arm, t, b: int(arm == "mix" and b <= 1))
        write_table(os.path.join(tmp, "t3b.csv"), lambda arm, t, b: int(arm != "droid"))
        expect_error(run, os.path.join(tmp, "t3b.csv"), outcomes=frozen3, outcomes_sha256=sha256_file(frozen3))
        write_table(t3, lambda arm, t, b: 1, extra=[{"round": 3, "task": TASKS[0], "block": 1, "slot": 1,
                                                     "endpoint": "s01-1", "judged": 1, "success": 1}])
        expect_error(run, t3)
        text = open(t1).read()
        dupcol = os.path.join(tmp, "dupcol.csv")
        open(dupcol, "w").write(text.replace("success,video", "success,success", 1))
        expect_error(read_table, dupcol, None)
        # grading must be complete before anything is printed
        t4 = os.path.join(tmp, "t4.csv")
        write_table(t4, lambda arm, t, b: int(arm != "droid"), step="")                      # no first grades
        expect_error(run, t4)
        write_table(t4, lambda arm, t, b: int(arm != "droid"), step=lambda row: 4 if row["block"] > 1 else "")
        expect_error(run, t4)
        write_table(t4, lambda arm, t, b: int(arm != "droid"), second=None)                  # no second grades
        expect_error(run, t4)
        write_table(t4, lambda arm, t, b: int(arm != "droid"), second=None,
                    step2=lambda row: 4 if row["block"] == 1 else "")                        # not the drawn episodes
        expect_error(run, t4)
        write_table(t4, lambda arm, t, b: int(arm != "droid"))
        drawn = set(regrade_pick(t4, p1path))
        assert len(drawn) == REGRADE_K and drawn == set(regrade_pick(t4, p1path))
        t5 = os.path.join(tmp, "t5.csv")
        write_table(t5, lambda arm, t, b: 1, video=lambda row: int(row["block"] == 1),
                    step=lambda row: 4 if row["block"] == 1 else "")
        assert len(regrade_pick(t5, p1path)) == 9          # fewer coded episodes than 18: all of them are drawn
        assert "without video 81" in run(t5)
        # impossible attempt counts and run positions
        write_table(t5, lambda arm, t, b: 1, attempts=0)
        expect_error(run, t5)
        write_table(t5, lambda arm, t, b: 1, run_index=lambda row: 1000 + (row["block"] - 1) * 3 + row["slot"])
        expect_error(run, t5)
        write_table(t5, lambda arm, t, b: 1, attempts=lambda row: "" if (row["block"], row["slot"]) == (1, 1) else 1)
        expect_error(run, t5)                                            # run positions need every attempt count
        # run order: a repeated attempt and a swapped pair take their blocks out of the sensitivity analysis
        t6 = os.path.join(tmp, "t6.csv")
        def idx(row):
            base = (row["block"] - 1) * 3 + row["slot"] + (row["task"] == TASKS[1] and (row["block"], row["slot"]) > (4, 1))
            return {1: 2, 2: 1}.get(base, base) if row["task"] == TASKS[0] else base
        write_table(t6, lambda arm, t, b: int(arm != "droid"), run_index=idx,
                    attempts=lambda row: 2 if (row["task"], row["block"], row["slot"]) == (TASKS[1], 4, 1) else 1)
        out = run(t6)
        assert "blocks that ran as planned 28 of 30" in out and "H1' mix vs droid: pairs 28" in out
        write_table(t6, lambda arm, t, b: 1, run_index="")
        assert "sensitivity analysis was not run" in run(t6)
        # the sensitivity gate: H1 not rejected in the primary analysis, rejected on the blocks that ran as
        # planned -> H2' is still not shown
        def few(arm, t, b):   # mix wins blocks 1-6 of the first task, droid wins blocks 7-10 of it
            return int(t == TASKS[0] and (arm == "mix" and b <= 6 or arm == "droid" and b >= 7))
        write_table(t6, few, attempts=lambda row: 2 if row["task"] == TASKS[0] and row["block"] >= 7 else 1,
                    run_index=lambda row: (row["block"] - 1) * 3 + row["slot"] + max(0, row["block"] - 6) * 3
                    if row["task"] == TASKS[0] else (row["block"] - 1) * 3 + row["slot"])
        out = run(t6)
        assert "H1 not rejected" in out and "H1' REJECTED, mix ahead" in out and "H2' not tested" in out
        assert not [l for l in out.splitlines() if l.strip().startswith("H2'") and "exact p" in l]
        # round 2: the plan needs 15 blocks of two, and its own assignment, commitment and filed plan file
        plan2 = synthetic_plan(2, rng)
        p2path = os.path.join(tmp, "plan2.json")
        json.dump(plan2, open(p2path, "w"))
        planned2 = plan_rows(p2path, 2)
        assert len(planned2) == 90
        m2 = {}
        for t in plan2["tasks"]:
            m2.update(zip([e["name"] for e in t["endpoints"]], rng.sample(("mix", "polaris"), 2)))
        names2 = [n for *_, n in sorted(planned2, key=lambda x: (TASKS.index(x[1]), x[2], x[4]))]
        c2 = map_commitment(m2, salt, names2)
        m2path = os.path.join(tmp, "map2.json")
        json.dump(m2, open(m2path, "w"))
        filed2 = os.path.join(tmp, "filed2.yaml")
        open(filed2, "w").write("".join(line.format(n, ARM_DIGEST[m2[n]]) for n in names2))
        extra = [{"round": 2, "task": t, "block": b, "slot": s, "endpoint": n, "judged": 1,
                  "success": int(m2[n] == "mix")} for _, t, b, s, n in planned2]
        frozen2 = os.path.join(tmp, "frozen2.csv")
        with open(frozen2, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=TABLE_COLS)
            w.writeheader()
            w.writerows(extra)
        t7 = os.path.join(tmp, "t7.csv")
        write_table(t7, lambda arm, t, b: int(arm != "droid"), extra=extra)
        r2 = dict(plan2=p2path, plan2_sha256=plan_sha256(p2path), map2=m2path, salt2=salt, commit2=c2,
                  filed_plan2=filed2, filed_plan2_sha256=sha256_file(filed2), outcomes2=frozen2,
                  outcomes2_sha256=sha256_file(frozen2))
        assert "H2 in round 2 REJECTED, mix ahead" in run(t7, **r2)
        expect_error(run, t7)                                    # round-2 rows without the round-2 inputs
        expect_error(run, t7, **{**r2, "outcomes2": None})
        flipped = [dict(r, success=1 - r["success"]) for r in extra]         # round-2 outcomes changed after the freeze
        write_table(t7, lambda arm, t, b: int(arm != "droid"), extra=flipped)
        expect_error(run, t7, **r2)
        write_table(t7, lambda arm, t, b: int(arm != "droid"), extra=[dict(r, video=1) for r in extra])
        expect_error(run, t7, **r2)                              # round 2 has no step grading here
        write_table(t7, lambda arm, t, b: int(arm != "droid"), extra=extra)
        expect_error(run, t7, **{**r2, "commit2": "0" * 64})
        expect_error(run, t7, **{**r2, "filed_plan2_sha256": "0" * 64})
        expect_error(run, t7, **{**r2, "plan2": p1path, "plan2_sha256": plan_sha256(p1path)})   # not 15 blocks of two
        write_table(t7, lambda arm, t, b: int(arm == "mix" and b <= 1), extra=extra)             # rule is H1: wrong arms
        expect_error(run, t7, **r2)
    print("selftest OK: sign test, exact interval agrees with the test for n <= 45, Wilson, exact sign-flip, "
          f"kappa, round-2 rule, exact power, conditional logit recovery (polaris {cl['coef']['polaris'][0]:+.2f}, "
          f"mix {cl['coef']['mix'][0]:+.2f}), position table, plan shape and canonical hash, assignment commitment, "
          "filed-plan check, the H2 gate, the sensitivity gate, binding to plan, filed plan, frozen outcomes and "
          "the score sheets, "
          "grading completeness, second-grading draw, attempt counts, run-order sensitivity, round 2")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("template"); p.add_argument("--plan", required=True); p.add_argument("--round", type=int, default=1)
    p.set_defaults(fn=cmd_template)
    p = sub.add_parser("planhash"); p.add_argument("plan"); p.add_argument("--round", type=int, default=1)
    p.set_defaults(fn=cmd_planhash)
    p = sub.add_parser("analyse"); p.add_argument("table"); p.add_argument("--plan1", required=True)
    for opt in ("--plan1-sha256", "--map", "--salt", "--filed-plan", "--outcomes", "--outcomes-sha256", "--sheet",
                "--key", "--key-sha256", "--resheet", "--rekey", "--rekey-sha256", "--plan2", "--plan2-sha256",
                "--map2", "--salt2", "--commit2", "--filed-plan2", "--filed-plan2-sha256", "--outcomes2",
                "--outcomes2-sha256"):
        p.add_argument(opt)
    p.set_defaults(fn=cmd_analyse)
    p = sub.add_parser("regrade"); p.add_argument("table"); p.add_argument("--plan1", required=True)
    p.set_defaults(fn=cmd_regrade)
    sub.add_parser("power").set_defaults(fn=cmd_power)
    sub.add_parser("selftest").set_defaults(fn=selftest)
    args = ap.parse_args()
    try:
        args.fn(args)
    except TableError as e:
        sys.exit(f"TABLE ERROR: {e}")


if __name__ == "__main__":
    main()
