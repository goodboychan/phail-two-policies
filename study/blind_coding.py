#!/usr/bin/env python3
"""Inventory, adjudication manifest and blind coding of the study's episode videos (PREREGISTRATION.md section 4).

The preparer runs this script. The grader opens only the folder that `code` or `regrade` writes: coded videos and
a blank score sheet. Nothing in that folder names an endpoint, an image, an episode id, an attempt or a run time.
The inventory, the manifest, the keys, the table and the preparation log go to a private folder that the grader
does not open. The script prints counts and hashes only, never a link between a code and an episode; a failure of
the video step is written to the private log, not to the screen.

Python 3.12 or later, standard library. Coding real videos needs the PyAV package (`av`) with Pillow; every video
is decoded and encoded again, so no metadata and no data embedded in the original stream is carried over.

Which attempt counts is not decided by hand. For every recorded attempt the script reads the platform's verdict
(the final label, else the provisional verdict, else the operator's score, as the platform's own reader does) and
applies section 4:
  Success                         -> the attempt is scored: success
  Fail, Ran out of time, Safety   -> the attempt is scored: failure
  System, Discarded, UNSCORED, no verdict, any other word -> the attempt is not scored
  the first scored attempt of a scheduled episode counts; an episode without one is missing.
If an episode has several attempts and the download does not order them, none of them counts.
One exception can be entered, with `override`: an attempt that is not scored, during which our own server failed,
counts as a failure. The exception needs the server log that shows the failure; a copy of it is kept.

Commands:
  manifest RUN_DIR --plan PLAN [--private DIR]
        Write DIR/inventory.csv (every downloaded attempt, RUN_DIR/attempts/*/episodes/*/*, as the download holds
        it), freeze it, and write DIR/manifest.csv: the inventory plus the columns counts, primary, reason, note,
        filled by the rules above. Prints the inventory's SHA-256.
  override --plan PLAN --uid UID --note TEXT --log FILE [--private DIR]
        Enter the exception for one attempt: keeps a copy of the server log FILE, records it in
        DIR/exceptions.csv with its SHA-256, and writes the manifest again.
  check --plan PLAN [--private DIR]
        Validate and print counts: the inventory is unchanged and still equals the download, every entered
        exception has its log, and the manifest is exactly what the rules give for the inventory and the
        exceptions. After `code`, the manifest and the exceptions must also be as frozen. Nothing is written.
  contact --plan PLAN --out DIR [--private DIR]
        For the preparer only: first, middle and last frame of every camera of every counted episode, as contact
        sheets, to see whether any camera shows a clock, a name or another overlay before coding.
  code --plan PLAN --out GRADE_DIR [--private DIR] [--crop [CAMERA=]W:H:X:Y ...]
        Validate as `check`, freeze the manifest, and give every counted episode that has a video a random code.
        Writes GRADE_DIR/<code>/{wrist,exterior_1,exterior_2}.mp4, GRADE_DIR/score_sheet.csv in random order,
        DIR/key_grade.csv, DIR/episode_table.csv (the outcomes; for `regrade` and the analysis), DIR/videos.csv
        (the SHA-256 of every source video) and records their SHA-256 in DIR/freeze.json. Prints the SHA-256 of
        the inventory, the manifest, the table of outcomes, the key and the freeze record.
        --crop keeps the rectangle W:H:X:Y of every frame; with CAMERA= (wrist, exterior_1 or exterior_2) it
        applies to that camera only, and the option can be given once per camera. It is frozen too.
  regrade --plan PLAN --out REGRADE_DIR [--private DIR]
        Fresh codes for the episodes that `prereg_analysis.py regrade` draws, with the crop of `code`. Stops if
        anything frozen has changed. Writes REGRADE_DIR like GRADE_DIR, and DIR/key_regrade.csv.
  merge --plan PLAN --sheet GRADE_DIR/score_sheet.csv --resheet REGRADE_DIR/score_sheet.csv [--private DIR] --out TABLE
        After both gradings are committed: opens the keys and writes the episode table with step and step2.
  selftest
"""
import argparse
import csv
import hashlib
import json
import os
import random
import re
import secrets
import shutil
import subprocess
import sys
import tempfile
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import prereg_analysis as pa  # noqa: E402

CAMERAS = (("image.wrist.mp4", "wrist.mp4"), ("image.exterior.mp4", "exterior_1.mp4"),
           ("image.exterior_2.mp4", "exterior_2.mp4"))
INV_COLS = ["task", "endpoint", "verdict", "verdict_source", "ended_by", "episode_index", "position", "run_ordinal",
            "trial", "created_ts_ns", "uid", "path", "instruction", "camera", "clutter", "notes"]
EXC_COLS = ["uid", "note", "evidence", "log_sha256"]
VIDEO_COLS = ["uid", "camera", "sha256"]
MANIFEST_COLS = ["counts", "primary", "reason", "note"] + INV_COLS
SHEET_COLS = ["order", "code", "task", "step", "note"]
KEY_COLS = ["code", "order", "task", "block", "slot", "endpoint", "uid", "path"]
SCORED = {"Success": "success", "Fail": "failure", "Ran out of time": "failure", "Safety": "failure"}
NOT_SCORED = ("System", "Discarded", "UNSCORED")  # the platform's other words; any unknown word is treated alike
SERVER_FAILURE = "server-failure"
FIXED_MTIME = 1798761600  # 2027-01-01T00:00:00Z, set on every file the grader opens
META_CONTAINER = {"major_brand", "minor_version", "compatible_brands", "encoder"}
META_STREAM = {"handler_name", "vendor_id", "language", "encoder"}


class CodingError(Exception):
    pass


# ---------- videos ----------

def parse_crop(items):
    """{coded file name: (w, h, x, y)} from --crop values of the form [CAMERA=]W:H:X:Y."""
    out = {}
    for text in items or []:
        cam, _, rect = text.rpartition("=")
        names = [d for _, d in CAMERAS if not cam or d == cam + ".mp4"]
        if not names:
            raise CodingError(f"--crop: no camera named {cam!r}")
        w, h, x, y = (int(v) for v in rect.split(":"))
        out.update({n: (w, h, x, y) for n in names})
    return out


def check_metadata(path):
    """A coded video may hold one video stream and only the tags that the encoder itself writes."""
    import av
    with av.open(path) as c:
        streams = list(c.streams)
        cm, sm = dict(c.metadata), [dict(s.metadata) for s in streams]
        kinds = [s.type for s in streams]
    if kinds != ["video"]:
        raise CodingError("a coded video holds something other than one video stream")
    if set(cm) - META_CONTAINER or any(set(m) - META_STREAM for m in sm):
        raise CodingError("a coded video carries a metadata tag that the encoder does not write")
    if sm[0].get("handler_name", "VideoHandler") != "VideoHandler":
        raise CodingError("a coded video carries a handler name")


def copy_video(src, dst, crop=None):
    """Decode one video and encode it again without metadata; crop=(w, h, x, y) keeps that rectangle."""
    try:
        import av
    except ImportError:
        raise CodingError("coding videos needs the PyAV package (av); it was not found")
    with av.open(src) as inp, av.open(dst, "w", format="mp4") as out:
        ist = inp.streams.video[0]
        ost, first, n = None, None, 0
        for frame in inp.decode(ist):
            img = frame.to_image()
            if crop:
                w, h, x, y = crop
                img = img.crop((x, y, x + w, y + h))
            w, h = img.size[0] - img.size[0] % 2, img.size[1] - img.size[1] % 2
            if img.size != (w, h):
                img = img.crop((0, 0, w, h))
            if ost is None:
                ost = out.add_stream("libx264", rate=ist.average_rate or 30)
                cc = ost.codec_context
                cc.width, cc.height, cc.pix_fmt = w, h, "yuv420p"
                cc.options = {"crf": "18"}
                if frame.pts is not None and ist.time_base is not None:
                    cc.time_base = ist.time_base
                    first = frame.pts
            new = av.VideoFrame.from_image(img)
            if first is not None and frame.pts is not None:
                new.pts, new.time_base = frame.pts - first, ist.time_base
            else:
                new.pts = n
            n += 1
            for pkt in ost.encode(new):
                out.mux(pkt)
        if ost is None:
            raise CodingError("a video holds no frame")
        for pkt in ost.encode():
            out.mux(pkt)
    check_metadata(dst)


def scan_bytes(path, forbidden):
    """No coded file may contain a string that identifies its episode."""
    data = open(path, "rb").read()
    if any(s and s.encode() in data for s in forbidden):
        raise CodingError("a coded file contains a string that identifies its episode")


def sample_frames(path, k=3):
    """First, middle and last frame of a video, as images."""
    import av
    with av.open(path) as c:
        frames = [f.to_image() for f in c.decode(c.streams.video[0])]
    if not frames:
        return []
    return [frames[round(i * (len(frames) - 1) / (k - 1))] for i in range(k)]


# ---------- files ----------

def private_dir(path):
    path = path or os.path.join(HERE, "private")
    os.makedirs(path, exist_ok=True)
    os.chmod(path, 0o700)
    return path


def write_private(path, cols, rows, replace=False):
    if os.path.exists(path) and not replace:
        raise CodingError(f"{path} exists; not overwriting")
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | (os.O_TRUNC if replace else os.O_EXCL), 0o600)
    with os.fdopen(fd, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


def log_private(priv, text):
    fd = os.open(os.path.join(priv, "prep.log"), os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    with os.fdopen(fd, "a") as f:
        f.write(text.rstrip("\n") + "\n")


def read_csv(path, cols=None):
    """Rows of a CSV file; a repeated column name, or a header other than cols, is refused."""
    try:
        return pa.read_table(path, cols)
    except pa.TableError as e:
        raise CodingError(str(e))


def new_out_dir(path):
    if os.path.exists(path) and os.listdir(path):
        raise CodingError(f"{path} exists and is not empty; not overwriting")
    os.makedirs(path, exist_ok=True)
    return path


def sha256_file(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def frozen(priv):
    path = os.path.join(priv, "freeze.json")
    return json.load(open(path)) if os.path.exists(path) else {}


def freeze(priv, files=(), **values):
    """Record the SHA-256 of private files, and other values, so that a later step can tell whether they changed."""
    d = frozen(priv)
    for n in files:
        if n in d:
            raise CodingError(f"{n} is frozen already")
        d[n] = sha256_file(os.path.join(priv, n))
    for k, v in values.items():
        if k in d:
            raise CodingError(f"{k} is frozen already")
        d[k] = v
    fd = os.open(os.path.join(priv, "freeze.json"), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        json.dump(d, f, indent=1)
    return d


def check_frozen(priv, names):
    d = frozen(priv)
    for n in names:
        if n not in d:
            raise CodingError(f"{n} was not frozen; run the earlier step first")
        if sha256_file(os.path.join(priv, n)) != d[n]:
            raise CodingError(f"{n} changed after it was frozen")
    return d


# ---------- inventory ----------

def load_json(text):
    """A JSON value of the download. A key that appears twice in one object is refused: the value that counts
    would depend on the reader."""
    def pairs(items):
        keys = [k for k, _ in items]
        if len(set(keys)) != len(keys):
            raise CodingError("the download holds a JSON record that names a key twice")
        return dict(items)
    return json.loads(text, object_pairs_hook=pairs)


def verdict_of(statics):
    """The verdict that counts for an episode, read as the platform's own reader reads it: the final label, else
    the provisional verdict, else the operator's score, else UNSCORED."""
    for key in ("eval.final_label", "eval.provisional_verdict"):
        value = statics.get(key)
        if value is not None:
            if not isinstance(value, dict) or not isinstance(value.get("outcome"), str):
                raise CodingError("the download holds a verdict record of an unexpected form")
            return value["outcome"], key
    if statics.get("eval.outcome") is None:
        return "UNSCORED", ""
    return str(statics["eval.outcome"]), "eval.outcome"


def scan(run_dir):
    """Every downloaded attempt as the download holds it, in a fixed order. Paths are relative to run_dir.
    An episode folder without statics is listed with the verdict source "no statics" and can never count,
    whatever its edits say. An episode folder without metadata, an id that is not 32 hexadecimal characters, a
    start time of an unexpected form, an edit other than a change of statics, or a record that names a key twice
    stops the scan. Nothing is passed over silently."""
    eps = []
    root = os.path.join(run_dir, "attempts")
    if not os.path.isdir(root):
        raise CodingError(f"{root} not found")
    for attempt in sorted(os.listdir(root), key=lambda a: (len(a), a)):
        base = os.path.join(root, attempt, "episodes")
        if not os.path.isdir(base):
            raise CodingError("the download holds an attempt folder without episodes")
        for d1 in sorted(os.listdir(base)):
            for d2 in sorted(os.listdir(os.path.join(base, d1))):
                ep = os.path.join(base, d1, d2)
                sp, mp = os.path.join(ep, "static.json"), os.path.join(ep, "meta.json")
                if not os.path.isfile(mp):
                    raise CodingError("the download holds an episode folder without meta.json")
                bare = not os.path.isfile(sp)
                st, meta = ({} if bare else load_json(open(sp).read())), load_json(open(mp).read())
                if not isinstance(st, dict) or not isinstance(meta, dict):
                    raise CodingError("the download holds statics or metadata of an unexpected form")
                ed = os.path.join(ep, "edits.jsonl")
                if os.path.isfile(ed):  # later edits of the statics, in order
                    for line in open(ed):
                        if line.strip():
                            e = load_json(line)
                            if not isinstance(e, dict) or e.get("op") != "set_static" or not isinstance(e.get("data"), dict):
                                raise CodingError("the download holds an edit that is not a change of statics")
                            st.update(e["data"])
                uid, ts = meta.get("uid"), meta.get("created_ts_ns")
                if not isinstance(uid, str) or not re.fullmatch(r"[0-9a-f]{32}", uid):
                    raise CodingError("the download holds an episode without a usable id")
                if ts is not None and (type(ts) is not int or ts <= 0):
                    raise CodingError("the download holds an episode with a start time that is not a positive number")
                verdict, source = ("UNSCORED", "no statics") if bare else verdict_of(st)
                g = lambda k: "" if st.get(k) is None else str(st.get(k))
                eps.append({"task": g("eval.task_id"), "endpoint": g("inference.policy.label"), "verdict": verdict,
                            "verdict_source": source, "ended_by": g("eval.ended_by"),
                            "episode_index": g("eval.episode_index"), "position": g("eval.meta.episode_position"),
                            "run_ordinal": g("eval.meta.run_ordinal"), "trial": g("eval.meta.trial"),
                            "created_ts_ns": "" if ts is None else str(ts), "uid": uid,
                            "path": os.path.relpath(ep, run_dir), "instruction": g("task"),
                            "camera": g("eval.external_camera"),
                            "clutter": json.dumps(st.get("eval.clutter"), ensure_ascii=True) if "eval.clutter" in st else "",
                            "notes": g("eval.notes")})
    if len({r["uid"] for r in eps}) != len(eps):
        raise CodingError("the download holds an episode id twice")
    return eps


def order_key(r):
    num = lambda v: int(v) if re.fullmatch(r"-?[0-9]+", str(v).strip()) else None
    return (num(r["created_ts_ns"]), num(r["position"]), num(r["episode_index"]))


def in_order(rows):
    """The rows by start time; None if the download does not order them (a missing or repeated start time)."""
    keys = [order_key(r)[0] for r in rows]
    if None in keys or len(set(keys)) != len(keys):
        return None
    return sorted(rows, key=lambda r: order_key(r)[0])


def automatic(inv, task_of, overrides=()):
    """The manifest that section 4 gives for an inventory: (counts, primary, reason) for every row, by uid."""
    out, groups = {}, defaultdict(list)
    for r in inv:
        if r["verdict_source"] == "no statics":  # never counts, and no exception can make it count
            out[r["uid"]] = ("0", "", "no statics")
        elif task_of.get(r["endpoint"]) == r["task"]:
            groups[r["endpoint"]].append(r)
        elif r["endpoint"] in task_of:
            raise CodingError("an attempt carries an endpoint name of the plan under another task; the download "
                              "and the plan do not belong together")
        elif r["task"] in set(task_of.values()):
            raise CodingError("an attempt of a task of the plan carries an endpoint name that is not in the plan")
        else:
            out[r["uid"]] = ("0", "", "not an episode of the plan")
    for name, rows in groups.items():
        ordered = in_order(rows) if len(rows) > 1 else rows
        if ordered is None:
            for r in rows:
                out[r["uid"]] = ("0", "", "attempts cannot be ordered")
            continue
        found = False
        for r in ordered:
            if found:
                out[r["uid"]] = ("0", "", "later attempt")
            elif r["verdict"] in SCORED:
                out[r["uid"]] = ("1", SCORED[r["verdict"]], "")
                found = True
            elif r["uid"] in overrides:
                out[r["uid"]] = ("1", "failure", SERVER_FAILURE)
                found = True
            else:
                out[r["uid"]] = ("0", "", f"not scored: {r['verdict']}")
    return out


def shown_in(log, evidence):
    """Whether the server log holds the quoted line (the evidence of an exception)."""
    evidence = (evidence or "").strip()
    if not evidence or not os.path.isfile(log or ""):
        return False
    return evidence in open(log, encoding="utf-8", errors="replace").read()


def exceptions(priv):
    """{uid: (note, evidence)} of the entered exceptions; each needs its kept server log, unchanged, and the
    quoted line must be in that log."""
    path = os.path.join(priv, "exceptions.csv")
    out = {}
    for r in (read_csv(path, EXC_COLS) if os.path.exists(path) else []):
        log = os.path.join(priv, "exceptions", r["uid"] + ".log")
        if r["uid"] in out or not r["note"].strip() or not os.path.isfile(log) \
                or sha256_file(log) != r["log_sha256"] or not shown_in(log, r["evidence"]):
            raise CodingError("an entered exception is repeated, has no note, or its kept server log is missing, "
                              "changed or does not hold the quoted line")
        out[r["uid"]] = (r["note"], r["evidence"])
    return out


def cmd_manifest(args):
    priv = private_dir(args.private)
    if frozen(priv):
        raise CodingError("this private folder already holds an inventory; use a new folder for a new download")
    task_of = {n: t for _, t, _, _, n in pa.plan_rows(args.plan, 1)}
    inv = scan(args.run_dir)
    auto = automatic(inv, task_of)
    write_private(os.path.join(priv, "inventory.csv"), INV_COLS, inv)
    d = freeze(priv, ["inventory.csv"], run_dir=os.path.abspath(args.run_dir))
    write_private(os.path.join(priv, "manifest.csv"), MANIFEST_COLS,
                  [{**r, "counts": auto[r["uid"]][0], "primary": auto[r["uid"]][1], "reason": auto[r["uid"]][2],
                    "note": ""} for r in inv])
    per = defaultdict(int)
    for r in inv:
        per[r["endpoint"]] += task_of.get(r["endpoint"]) == r["task"]
    words = sorted({r["verdict"] for r in inv} - set(SCORED) - set(NOT_SCORED))
    print(f"attempts found {len(inv)}; scheduled episodes {len(task_of)}, of them without an attempt "
          f"{sum(per[n] == 0 for n in task_of)}, with several attempts {sum(per[n] > 1 for n in task_of)}, with an "
          f"attempt that counts {sum(v[0] == '1' for v in auto.values())}; attempts that cannot be ordered "
          f"{sum(v[2] == 'attempts cannot be ordered' for v in auto.values())}; verdict words outside the "
          f"platform's vocabulary: {len(words)}; inventory sha256 {d['inventory.csv']}")


def counted(priv, plan_path):
    """The validated manifest. Returns the plan rows, {endpoint name: the row that counts},
    {name: number of attempts}, {name: run position of the counted attempt within its task} and the run folder."""
    planned = pa.plan_rows(plan_path, 1)
    task_of = {n: t for _, t, _, _, n in planned}
    d = check_frozen(priv, ["inventory.csv"])
    if "manifest.csv" in d:  # after `code`: the manifest and the exceptions as they were frozen
        check_frozen(priv, ["manifest.csv"] + (["exceptions.csv"] if "exceptions.csv" in d else []))
        if ("exceptions.csv" in d) != os.path.exists(os.path.join(priv, "exceptions.csv")):
            raise CodingError("the exceptions changed after they were frozen")
    inv = read_csv(os.path.join(priv, "inventory.csv"), INV_COLS)
    if scan(d["run_dir"]) != inv:
        raise CodingError("the download no longer equals the inventory")
    rows = read_csv(os.path.join(priv, "manifest.csv"), MANIFEST_COLS)
    if [{c: r[c] for c in INV_COLS} for r in rows] != inv:
        raise CodingError("the manifest's rows are not the rows of the inventory")
    exc = exceptions(priv)
    by_uid = {r["uid"]: r for r in inv}
    if any(u not in by_uid or by_uid[u]["verdict"] in SCORED for u in exc):
        raise CodingError("an exception is entered for an attempt that is scored or is not in the inventory")
    auto = automatic(inv, task_of, set(exc))
    # An entered exception either makes its attempt count, or an earlier attempt of the same episode counts
    # (for example an earlier attempt with an exception of its own, whichever was entered first).
    if any(auto[u][2] not in (SERVER_FAILURE, "later attempt") for u in exc):
        raise CodingError("an entered exception cannot apply: the attempt is not an episode of the plan or has no "
                          "statics")
    for line, r in enumerate(rows, start=2):
        if (r["counts"], r["primary"], r["reason"], r["note"]) != auto[r["uid"]] + (exc.get(r["uid"], ("",))[0],):
            raise CodingError(f"manifest line {line}: counts, primary, reason or note is not what the rules give")
    chosen = {r["endpoint"]: r for r in rows if r["counts"] == "1"}
    attempts = defaultdict(int)
    for r in rows:
        attempts[r["endpoint"]] += task_of.get(r["endpoint"]) == r["task"]
    run_pos = {}
    for task in pa.TASKS:
        order = in_order([r for r in rows if r["task"] == task and task_of.get(r["endpoint"]) == task])
        if order:
            run_pos.update({r["endpoint"]: i for i, r in enumerate(order, start=1) if r["counts"] == "1"})
    return planned, chosen, dict(attempts), run_pos, d["run_dir"]


def cmd_override(args):
    priv = private_dir(args.private)
    if "manifest.csv" in frozen(priv):
        raise CodingError("the manifest is frozen")
    inv = read_csv(os.path.join(priv, "inventory.csv"), INV_COLS)
    hit = [r for r in inv if r["uid"] == args.uid]
    if len(hit) != 1 or hit[0]["verdict"] in SCORED or not args.note.strip() \
            or not shown_in(args.log, getattr(args, "evidence", None)):
        raise CodingError("the exception needs the id of one attempt that is not scored, a note, the server log "
                          "that shows the failure, and a line quoted from that log")
    exc = exceptions(priv)
    if args.uid in exc:
        raise CodingError("this exception is entered already")
    task_of = {n: t for _, t, _, _, n in pa.plan_rows(args.plan, 1)}
    auto = automatic(inv, task_of, set(exc) | {args.uid})
    if auto[args.uid][2] != SERVER_FAILURE:
        raise CodingError("the exception cannot apply: an earlier attempt of that episode counts, the attempt is "
                          "not an episode of the plan, or it has no statics")
    # The result depends only on the set of exceptions, not on the order in which they were entered. If anything
    # fails after this point, the exception list and the manifest are put back as they were.
    epath, mpath = os.path.join(priv, "exceptions.csv"), os.path.join(priv, "manifest.csv")
    before = {f: (open(f, "rb").read() if os.path.exists(f) else None) for f in (epath, mpath)}
    os.makedirs(os.path.join(priv, "exceptions"), mode=0o700, exist_ok=True)
    kept = os.path.join(priv, "exceptions", args.uid + ".log")
    try:
        shutil.copyfile(args.log, kept)
        os.chmod(kept, 0o600)
        exc[args.uid] = (args.note.strip(), args.evidence.strip())
        shas = {u: sha256_file(os.path.join(priv, "exceptions", u + ".log")) for u in exc}
        write_private(epath, EXC_COLS, [{"uid": u, "note": exc[u][0], "evidence": exc[u][1], "log_sha256": shas[u]}
                                        for u in sorted(exc)], replace=True)
        write_private(mpath, MANIFEST_COLS,
                      [{**r, "counts": auto[r["uid"]][0], "primary": auto[r["uid"]][1], "reason": auto[r["uid"]][2],
                        "note": exc.get(r["uid"], ("",))[0]} for r in inv], replace=True)
        counted(priv, args.plan)
    except Exception:
        for f, data in before.items():
            if data is None:
                if os.path.exists(f):
                    os.remove(f)
            else:
                with open(f, "wb") as out:
                    out.write(data)
                os.chmod(f, 0o600)
        if os.path.exists(kept):
            os.remove(kept)
        raise
    print("exception entered with its server log; the manifest was written again by the rules")


def cameras(r, run_dir):
    return [(src, dst) for src, dst in CAMERAS if os.path.isfile(os.path.join(run_dir, r["path"], src))]


def cmd_check(args):
    priv = private_dir(args.private)
    planned, chosen, attempts, run_pos, run_dir = counted(priv, args.plan)
    rows = read_csv(os.path.join(priv, "manifest.csv"), MANIFEST_COLS)
    print(f"manifest valid: scheduled episodes {len(planned)}, with an attempt that counts {len(chosen)}, "
          f"missing {len(planned) - len(chosen)}; with a video "
          f"{sum(bool(cameras(r, run_dir)) for r in chosen.values())}; with more than one attempt "
          f"{sum(v > 1 for v in attempts.values())}; exceptions that apply "
          f"{sum(r['reason'] == SERVER_FAILURE for r in rows)}; attempts that cannot be ordered "
          f"{sum(r['reason'] == 'attempts cannot be ordered' for r in rows)}; run order known for {len(run_pos)}; "
          f"inventory sha256 {sha256_file(os.path.join(priv, 'inventory.csv'))}; "
          f"manifest sha256 {sha256_file(os.path.join(priv, 'manifest.csv'))}")


def cmd_contact(args):
    from PIL import Image
    priv = private_dir(args.private)
    _, chosen, _, _, run_dir = counted(priv, args.plan)
    new_out_dir(args.out)
    os.chmod(args.out, 0o700)
    rows = [r for r in chosen.values() if cameras(r, run_dir)]
    random.SystemRandom().shuffle(rows)
    tw, per_page = 320, 12
    for _, cam in CAMERAS:
        for page in range(0, len(rows), per_page):
            tiles = []
            for r in rows[page:page + per_page]:
                src = next((s for s, d in cameras(r, run_dir) if d == cam), None)
                frames = sample_frames(os.path.join(run_dir, r["path"], src)) if src else []
                tiles.append([f.resize((tw, max(1, round(f.size[1] * tw / f.size[0])))) for f in frames])
            th = max((f.size[1] for t in tiles for f in t), default=1)
            sheet = Image.new("RGB", (tw * 3, th * len(tiles)), "black")
            for i, t in enumerate(tiles):
                for j, f in enumerate(t):
                    sheet.paste(f, (j * tw, i * th))
            sheet.save(os.path.join(args.out, f"{cam[:-4]}_{page // per_page + 1:02d}.png"))
    print(f"contact sheets for {len(rows)} episodes written; they are for the preparer only")


# ---------- coding ----------

def issue(rows, out_dir, key_path, crop, priv, run_dir, copier=copy_video, rng=None, avoid=()):
    """Random code per row, coded videos, a shuffled blank sheet, and the private key. The episodes are processed
    in a random order of their own, so the creation order of the folders says nothing about the schedule."""
    rng = rng or random.SystemRandom()
    new_out_dir(out_dir)
    codes = set()
    while len(codes) < len(rows):
        c = secrets.token_hex(4)
        if c not in avoid:
            codes.add(c)
    codes = list(codes)
    rng.shuffle(codes)
    work = list(rows)
    rng.shuffle(work)
    key = []
    for r, code in zip(work, codes):
        d = os.path.join(out_dir, code)
        os.makedirs(d)
        src_dir = os.path.join(run_dir, r["path"])
        secret = [r["uid"], src_dir] + [p for p in src_dir.split(os.sep) if len(p) >= 12]
        try:
            for src, dst in cameras(r, run_dir):
                copier(os.path.join(src_dir, src), os.path.join(d, dst), (crop or {}).get(dst))
                scan_bytes(os.path.join(d, dst), secret)
                os.utime(os.path.join(d, dst), (FIXED_MTIME, FIXED_MTIME))
        except Exception as e:
            log_private(priv, f"video step failed: {type(e).__name__}: {e} [{src_dir}]")
            raise CodingError("the video step failed for one episode; the details are in prep.log in the private "
                              "folder; delete the unfinished output folder before the next run")
        os.utime(d, (FIXED_MTIME, FIXED_MTIME))
        key.append({"code": code, "task": r["task"], "block": r["block"], "slot": r["slot"],
                    "endpoint": r["endpoint"], "uid": r["uid"], "path": r["path"]})
    order = list(key)
    rng.shuffle(order)
    sheet = os.path.join(out_dir, "score_sheet.csv")
    with open(sheet, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=SHEET_COLS)
        w.writeheader()
        for i, k in enumerate(order, 1):
            k["order"] = i
            w.writerow({"order": i, "code": k["code"], "task": k["task"], "step": "", "note": ""})
    os.utime(sheet, (FIXED_MTIME, FIXED_MTIME))
    os.utime(out_dir, (FIXED_MTIME, FIXED_MTIME))
    write_private(key_path, KEY_COLS, sorted(key, key=lambda k: k["code"]))
    return key


def placed(planned, chosen):
    """The counted rows with their place in the schedule."""
    out = []
    for _, task, block, slot, name in planned:
        if name in chosen:
            out.append({**chosen[name], "block": block, "slot": slot})
    return out


def source_hashes(rows, run_dir):
    return [{"uid": r["uid"], "camera": dst, "sha256": sha256_file(os.path.join(run_dir, r["path"], src))}
            for r in rows for src, dst in cameras(r, run_dir)]


def cmd_code(args, copier=copy_video):
    priv = private_dir(args.private)
    planned, chosen, attempts, run_pos, run_dir = counted(priv, args.plan)
    for name in ("episode_table.csv", "key_grade.csv"):
        if os.path.exists(os.path.join(priv, name)):
            raise CodingError(f"{name} exists; not coding twice")
    if "manifest.csv" in frozen(priv):
        raise CodingError("the manifest is frozen already; not coding twice")
    crop = parse_crop(args.crop)
    rows = placed(planned, chosen)
    with_video = [r for r in rows if cameras(r, run_dir)]
    issue(with_video, args.out, os.path.join(priv, "key_grade.csv"), crop, priv, run_dir, copier)
    has_video = {r["endpoint"] for r in with_video}
    table = []
    for rnd, task, block, slot, name in planned:
        r = chosen.get(name)
        table.append({"round": rnd, "task": task, "block": block, "slot": slot, "endpoint": name,
                      "judged": int(r is not None), "success": "" if r is None else int(r["primary"] == "success"),
                      "video": int(name in has_video), "step": "", "step2": "", "time_s": "",
                      "run_index": run_pos.get(name, ""), "attempts": attempts.get(name, 0)})
    write_private(os.path.join(priv, "episode_table.csv"), pa.TABLE_COLS, table)
    write_private(os.path.join(priv, "videos.csv"), VIDEO_COLS, source_hashes(with_video, run_dir))
    d = freeze(priv, ["manifest.csv", "episode_table.csv", "key_grade.csv", "videos.csv"]
               + (["exceptions.csv"] if os.path.exists(os.path.join(priv, "exceptions.csv")) else []),
               crop=args.crop or [])
    print(f"coded {len(with_video)} episodes into {args.out}; scheduled episodes with an outcome {len(rows)}, "
          f"missing {len(planned) - len(rows)}, with an outcome but no video {len(rows) - len(with_video)}; "
          f"the key and the table are in the private folder. To publish before the key is opened: inventory sha256 "
          f"{d['inventory.csv']}, manifest sha256 {d['manifest.csv']}, table of outcomes sha256 "
          f"{d['episode_table.csv']}, key sha256 {d['key_grade.csv']}, freeze record sha256 "
          f"{sha256_file(os.path.join(priv, 'freeze.json'))}")


def cmd_regrade(args, copier=copy_video):
    priv = private_dir(args.private)
    d = check_frozen(priv, ["inventory.csv", "manifest.csv", "episode_table.csv", "key_grade.csv", "videos.csv"])
    planned, chosen, _, _, run_dir = counted(priv, args.plan)
    want = set(pa.regrade_pick(os.path.join(priv, "episode_table.csv"), args.plan))  # prereg_analysis.py regrade
    sel = [r for r in placed(planned, chosen) if (r["task"], r["block"], r["slot"]) in want]
    if len(sel) != len(want) or not all(cameras(r, run_dir) for r in sel):
        raise CodingError("a drawn episode has no counted attempt with a video in the manifest")
    drawn = {r["uid"] for r in sel}
    was = {(v["uid"], v["camera"]): v["sha256"] for v in read_csv(os.path.join(priv, "videos.csv"), VIDEO_COLS)
           if v["uid"] in drawn}
    if {(v["uid"], v["camera"]): v["sha256"] for v in source_hashes(sel, run_dir)} != was:
        raise CodingError("the source videos of a drawn episode are not those that were coded for the first "
                          "grading (a camera is missing or added, or a video has changed)")
    first = {k["code"] for k in read_csv(os.path.join(priv, "key_grade.csv"), KEY_COLS)}
    issue(sel, args.out, os.path.join(priv, "key_regrade.csv"), parse_crop(d["crop"]), priv, run_dir, copier,
          avoid=first)
    d = freeze(priv, ["key_regrade.csv"])
    print(f"coded {len(sel)} episodes for the second grading into {args.out}; to publish before the key is "
          f"opened: second key sha256 {d['key_regrade.csv']}, freeze record sha256 "
          f"{sha256_file(os.path.join(priv, 'freeze.json'))}")


def read_sheet(path, key):
    """The grades of a score sheet, by code. Its codes, their order and their tasks must be those of the key,
    each code once, each with a step from 0 to 4."""
    rows = read_csv(path, SHEET_COLS)
    out = {}
    for r in rows:
        v = (r.get("step") or "").strip()
        if r["code"] in out:
            raise CodingError(f"{path}: code {r['code']} has two rows")
        if v == "":
            raise CodingError(f"{path}: code {r['code']} has no step")
        if v not in ("0", "1", "2", "3", "4"):
            raise CodingError(f"{path}: code {r['code']} has step {v!r}")
        out[r["code"]] = v
    issued = sorted(((k["code"], k["order"], k["task"]) for k in key), key=lambda x: int(x[1]))
    if [(r["code"], r["order"], r["task"]) for r in rows] != issued:
        raise CodingError(f"{path}: its codes, order or tasks are not those that were issued, row by row")
    return out


def cmd_merge(args):
    priv = private_dir(args.private)
    if not args.sheet or not args.resheet:
        raise CodingError("merge needs the score sheets of both gradings")
    check_frozen(priv, ["inventory.csv", "manifest.csv", "episode_table.csv", "key_grade.csv", "key_regrade.csv",
                        "videos.csv"])
    # the download, the inventory, the exceptions and the manifest are still as frozen, and so is every source video
    planned, chosen, _, _, run_dir = counted(priv, args.plan)
    if source_hashes(placed(planned, chosen), run_dir) != read_csv(os.path.join(priv, "videos.csv"), VIDEO_COLS):
        raise CodingError("the source videos are not those that were coded for the first grading")
    table = read_csv(os.path.join(priv, "episode_table.csv"), pa.TABLE_COLS)
    at = {(r["task"], r["block"], r["slot"]): r for r in table}
    for sheet, key_name, col in ((args.sheet, "key_grade.csv", "step"), (args.resheet, "key_regrade.csv", "step2")):
        key = read_csv(os.path.join(priv, key_name), KEY_COLS)
        for k in key:  # the key names the counted attempt of each of its episodes, as the manifest has it
            c = chosen.get(k["endpoint"])
            if c is None or (c["uid"], c["path"], c["task"]) != (k["uid"], k["path"], k["task"]):
                raise CodingError(f"{key_name} names an episode that is not the counted attempt of the manifest")
        grades = read_sheet(sheet, key)
        for k in key:
            at[(k["task"], k["block"], k["slot"])][col] = grades[k["code"]]
    if os.path.exists(args.out):
        raise CodingError(f"{args.out} exists; not overwriting")
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=pa.TABLE_COLS)
        w.writeheader()
        w.writerows(table)
    print(f"table written to {args.out}: {sum(r['step'] != '' for r in table)} first grades, "
          f"{sum(r['step2'] != '' for r in table)} second grades")


# ---------- self-test ----------

def expect_error(fn, *a, **k):
    stdout, sys.stdout = sys.stdout, open(os.devnull, "w")
    try:
        fn(*a, **k)
    except CodingError:
        return
    finally:
        sys.stdout = stdout
    raise AssertionError(f"{fn.__name__} accepted an invalid input")


def quiet(fn, *a, **k):
    stdout, sys.stdout = sys.stdout, open(os.devnull, "w")
    try:
        return fn(*a, **k)
    finally:
        sys.stdout = stdout


def real_video_test(tmp):
    """With PyAV: a tagged source video goes through the real video step and comes out without its tags."""
    try:
        import av
        from PIL import Image
    except ImportError:
        return "real-video check SKIPPED (PyAV or Pillow not installed here)"
    uid, label = secrets.token_hex(16), "label-" + secrets.token_hex(6)
    src, dst, cropped = (os.path.join(tmp, n) for n in ("tagged.mp4", "clean.mp4", "cropped.mp4"))
    with av.open(src, "w", format="mp4") as out:
        out.metadata["title"] = uid
        out.metadata["comment"] = label
        st = out.add_stream("libx264", rate=15)
        st.codec_context.width, st.codec_context.height, st.codec_context.pix_fmt = 96, 64, "yuv420p"
        st.metadata["handler_name"] = label
        rng = random.Random(3)
        for i in range(30):
            img = Image.new("RGB", (96, 64), (rng.randrange(256), i * 8 % 256, 60))
            for pkt in st.encode(av.VideoFrame.from_image(img)):
                out.mux(pkt)
        for pkt in st.encode():
            out.mux(pkt)
    raw = open(src, "rb").read()
    assert uid.encode() in raw and label.encode() in raw, "the test source does not carry its tags"
    try:
        check_metadata(src)
        raise AssertionError("the metadata check accepted a tagged video")
    except CodingError:
        pass
    copy_video(src, dst)
    copy_video(src, cropped, (48, 32, 10, 10))
    for path, size in ((dst, (96, 64)), (cropped, (48, 32))):
        data = open(path, "rb").read()
        assert uid.encode() not in data and label.encode() not in data, "a tag survived the video step"
        scan_bytes(path, [uid, label])
        with av.open(path) as c:
            v = c.streams.video[0]
            assert (v.codec_context.width, v.codec_context.height) == size and sum(1 for _ in c.decode(v)) == 30
    assert len(sample_frames(dst)) == 3
    return "real-video check OK (tagged source, tags gone after the video step, crop, frame count)"


def selftest(args=None):
    rng = random.Random(5)
    calls = []

    def stub(src, dst, crop):  # stands in for the video step: writes bytes that carry nothing from the source
        calls.append(src)
        open(dst, "wb").write(b"video")

    def leaky(src, dst, crop):  # a video step that copies the source: must be caught
        shutil.copyfile(src, dst)

    ns = argparse.Namespace
    assert parse_crop(None) == {} and set(parse_crop(["10:8:0:0"])) == {d for _, d in CAMERAS}
    assert parse_crop(["wrist=10:8:1:2", "exterior_2=4:4:0:0"]) == {"wrist.mp4": (10, 8, 1, 2), "exterior_2.mp4": (4, 4, 0, 0)}
    # the verdict is read as the platform reads it
    assert verdict_of({"eval.outcome": "Fail", "eval.final_label": {"outcome": "Success"}}) == ("Success", "eval.final_label")
    assert verdict_of({"eval.outcome": "Fail", "eval.provisional_verdict": {"outcome": "Safety"},
                       "eval.final_label": None}) == ("Safety", "eval.provisional_verdict")
    assert verdict_of({"eval.outcome": "Ran out of time"}) == ("Ran out of time", "eval.outcome")
    assert verdict_of({}) == ("UNSCORED", "")
    with tempfile.TemporaryDirectory() as tmp:
        plan = pa.synthetic_plan(1, rng)
        plan_path = os.path.join(tmp, "plan.json")
        json.dump(plan, open(plan_path, "w"))
        planned = pa.plan_rows(plan_path, 1)
        run = os.path.join(tmp, "run")
        secret = []  # every string the grader must not see

        def attempt(idx, task, name, outcome, cams=CAMERAS, final=None, ts=None):
            ep = os.path.join(run, "attempts", str(idx), "episodes", "000000000000", "000000000000")
            os.makedirs(ep)
            uid = secrets.token_hex(16)
            secret.extend([uid, f"attempts/{idx}/", name])
            st = {"eval.task_id": task, "inference.policy.label": name, "eval.episode_index": 0,
                  "eval.meta.episode_position": str(idx - 1), "task": "Put it in", "eval.clutter": ["Pen"],
                  "eval.external_camera": "left"}
            if final:
                st["eval.final_label"] = {"outcome": final, "items": None}
            json.dump(st, open(os.path.join(ep, "static.json"), "w"))
            json.dump({"uid": uid, "created_ts_ns": 10 ** 18 + idx if ts is None else ts},
                      open(os.path.join(ep, "meta.json"), "w"))
            if outcome is not None:
                open(os.path.join(ep, "edits.jsonl"), "w").write(json.dumps(
                    {"op": "set_static", "data": {"eval.outcome": outcome}}) + "\n")
            for src, _ in cams:
                open(os.path.join(ep, src), "wb").write(f"meta uid={uid} {name}".encode())
            return uid

        truth = {}
        for idx, (_, task, block, slot, name) in enumerate(planned, start=1):
            truth[name] = rng.choice(["Success", "Fail", "Ran out of time", "Safety"])
            attempt(idx, task, name, truth[name])
        priv, grade, regrade = os.path.join(tmp, "private"), os.path.join(tmp, "grade"), os.path.join(tmp, "regrade")
        quiet(cmd_manifest, ns(run_dir=run, plan=plan_path, private=priv))
        man = read_csv(os.path.join(priv, "manifest.csv"), MANIFEST_COLS)
        assert len(man) == 90 and all(r["counts"] == "1" and r["primary"] == SCORED[r["verdict"]] for r in man)
        assert not any(os.path.isabs(r["path"]) for r in man)
        quiet(cmd_check, ns(plan=plan_path, private=priv))
        expect_error(cmd_manifest, ns(run_dir=run, plan=plan_path, private=priv))   # one inventory per folder
        # a video step that leaks is caught, and the error names no episode
        try:
            quiet(cmd_code, ns(plan=plan_path, out=os.path.join(tmp, "leak"), private=priv, crop=None), copier=leaky)
            raise AssertionError("a leaking video step must stop the coding")
        except CodingError as e:
            assert not any(s in str(e) for s in secret)
        for name in ("key_grade.csv", "episode_table.csv"):
            assert not os.path.exists(os.path.join(priv, name))
        assert "manifest.csv" not in frozen(priv)
        quiet(cmd_code, ns(plan=plan_path, out=grade, private=priv, crop=["wrist=10:8:0:0"]), copier=stub)
        assert calls[:9] != [os.path.join(run, "attempts", str(i), "episodes", "000000000000", "000000000000", c)
                             for i in (1, 2, 3) for c, _ in CAMERAS], "episodes were processed in schedule order"
        assert frozen(priv)["crop"] == ["wrist=10:8:0:0"]
        # a source video that changes between the gradings stops the second coding
        t0, b0, s0 = pa.regrade_pick(os.path.join(priv, "episode_table.csv"), plan_path)[0]
        k0 = [k for k in read_csv(os.path.join(priv, "key_grade.csv"), KEY_COLS)
              if (k["task"], k["block"], k["slot"]) == (t0, str(b0), str(s0))][0]
        victim = os.path.join(run, k0["path"], CAMERAS[0][0])
        kept = open(victim, "rb").read()
        open(victim, "wb").write(b"another video")
        expect_error(cmd_regrade, ns(plan=plan_path, out=regrade, private=priv), copier=stub)
        os.remove(victim)                                                    # a camera of a drawn episode is gone
        expect_error(cmd_regrade, ns(plan=plan_path, out=regrade, private=priv), copier=stub)
        open(victim, "wb").write(kept)
        quiet(cmd_regrade, ns(plan=plan_path, out=regrade, private=priv), copier=stub)

        def visible(folder):  # every name and every byte the grader can open
            blob = []
            for root, dirs, files in os.walk(folder):
                blob += [os.path.relpath(os.path.join(root, x), folder) for x in dirs + files]
                blob += [open(os.path.join(root, f), "rb").read().decode("latin-1") for f in files]
            return "\n".join(blob)

        for folder, n in ((grade, 90), (regrade, 18)):
            seen = visible(folder)
            assert not any(s in seen for s in secret), "a private string is visible to the grader"
            sheet = read_csv(os.path.join(folder, "score_sheet.csv"), SHEET_COLS)
            assert len(sheet) == n and [r["order"] for r in sheet] == [str(i) for i in range(1, n + 1)]
            assert len({r["code"] for r in sheet}) == n and all(r["step"] == "" for r in sheet)
            assert sorted(os.listdir(folder)) == sorted([r["code"] for r in sheet] + ["score_sheet.csv"])
            for r in sheet:
                assert sorted(os.listdir(os.path.join(folder, r["code"]))) == sorted(d for _, d in CAMERAS)
            assert {os.stat(os.path.join(folder, r["code"], "wrist.mp4")).st_mtime for r in sheet} == {FIXED_MTIME}
        assert len(calls) == (90 + 18) * 3
        key = read_csv(os.path.join(priv, "key_grade.csv"), KEY_COLS)
        rekey = read_csv(os.path.join(priv, "key_regrade.csv"), KEY_COLS)
        assert len({(k["task"], k["block"], k["slot"]) for k in key}) == 90
        assert not {k["code"] for k in key} & {k["code"] for k in rekey}, "second grading must use fresh codes"
        assert os.stat(os.path.join(priv, "key_grade.csv")).st_mode & 0o077 == 0
        # the 18 are the draw of prereg_analysis.py regrade
        table = os.path.join(priv, "episode_table.csv")
        cli = subprocess.run([sys.executable, os.path.join(HERE, "prereg_analysis.py"), "regrade", table,
                              "--plan1", plan_path], capture_output=True, text=True, check=True).stdout.split()
        assert len(cli) == 18 and {f"{k['task']},{k['block']},{k['slot']}" for k in rekey} == set(cli)
        # the key's endpoint is the plan's endpoint for that slot; the table holds the outcome, the run order
        # and the number of attempts
        at = {(t, str(b), str(s)): n for _, t, b, s, n in planned}
        for k in key:
            assert at[(k["task"], k["block"], k["slot"])] == k["endpoint"]
        for r in read_csv(table, pa.TABLE_COLS):
            assert r["success"] == str(int(truth[r["endpoint"]] == "Success")) and r["attempts"] == "1"
            assert r["judged"] == "1" and r["video"] == "1"
        for task in pa.TASKS:  # the synthetic download was written in plan order
            mine = [r for r in read_csv(table, pa.TABLE_COLS) if r["task"] == task]
            assert [int(r["run_index"]) for r in mine] == list(range(1, 31))
        # sheet order is not the schedule order
        sheet = read_csv(os.path.join(grade, "score_sheet.csv"), SHEET_COLS)
        pos = {k["code"]: (pa.TASKS.index(k["task"]), int(k["block"]), int(k["slot"])) for k in key}
        assert [pos[r["code"]] for r in sheet] != sorted(pos[r["code"]] for r in sheet)

        # merge: grades come back to the right rows; a blank, wrong or repeated grade, a changed sheet, a
        # missing second sheet or a repeated column stops it
        def put(path, rs, cols=SHEET_COLS):
            with open(path, "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(cols)
                w.writerows([[r[c] for c in SHEET_COLS] for r in rs])

        def fill(folder, base):
            p = os.path.join(folder, "score_sheet.csv")
            rs = read_csv(p, SHEET_COLS)
            for r in rs:
                r["step"] = str((int(r["code"], 16) + base) % 5)
            put(p, rs)
            return rs
        gs = fill(grade, 0)
        fill(regrade, 1)
        bad = os.path.join(tmp, "bad.csv")
        put(bad, gs + [dict(gs[0], step="0")])
        expect_error(read_sheet, bad, key)                                   # a code twice
        put(bad, [dict(gs[0], task="other")] + gs[1:])
        expect_error(read_sheet, bad, key)                                   # a changed task
        put(bad, [dict(gs[0], order="90"), dict(gs[-1], order="1")] + gs[1:-1])
        expect_error(read_sheet, bad, key)                                   # a changed order
        put(bad, gs[1:])
        expect_error(read_sheet, bad, key)                                   # a row is gone
        put(bad, gs[::-1])
        expect_error(read_sheet, bad, key)                                   # the rows in another sequence
        put(bad, [dict(gs[0], step="")] + gs[1:])
        expect_error(read_sheet, bad, key)                                   # a blank grade
        put(bad, gs, cols=["order", "code", "task", "step", "step"])
        expect_error(read_sheet, bad, key)                                   # a column twice
        out = os.path.join(tmp, "table.csv")
        expect_error(cmd_merge, ns(plan=plan_path, sheet=os.path.join(grade, "score_sheet.csv"), resheet=None,
                                   private=priv, out=out))
        both = dict(plan=plan_path, sheet=os.path.join(grade, "score_sheet.csv"),
                    resheet=os.path.join(regrade, "score_sheet.csv"), private=priv)
        open(victim, "ab").write(b" ")                                       # a source video changed after coding
        expect_error(cmd_merge, ns(out=os.path.join(tmp, "t0.csv"), **both))
        os.remove(victim)                                                    # or is gone
        expect_error(cmd_merge, ns(out=os.path.join(tmp, "t0.csv"), **both))
        open(victim, "wb").write(kept)
        ed0 = os.path.join(run, k0["path"], "edits.jsonl")
        kept_ed = open(ed0).read()
        open(ed0, "a").write(json.dumps({"op": "set_static", "data": {"eval.outcome": "Success"}}) + "\n")
        expect_error(cmd_merge, ns(out=os.path.join(tmp, "t1.csv"), **both))  # the download changed after the freeze
        open(ed0, "w").write(kept_ed)
        quiet(cmd_merge, ns(out=out, **both))
        merged = {(r["task"], r["block"], r["slot"]): r for r in read_csv(out, pa.TABLE_COLS)}
        for k in key:
            assert merged[(k["task"], k["block"], k["slot"])]["step"] == str(int(k["code"], 16) % 5)
        for k in rekey:
            assert merged[(k["task"], k["block"], k["slot"])]["step2"] == str((int(k["code"], 16) + 1) % 5)
        assert sum(r["step2"] != "" for r in merged.values()) == 18
        rows = pa.load_round(out, plan_path, 1, pa.plan_names(plan_path))  # the analysis script accepts the table,
        pa.validate_grading(rows)                                          # both gradings are complete,
        pa.check_outcomes(out, table, sha256_file(table))                  # it adds only grades to the frozen table,
        for col, folder, kname in (("step", grade, "key_grade.csv"), ("step2", regrade, "key_regrade.csv")):
            kpath = os.path.join(priv, kname)                              # and the grades are those of the sheets
            pa.check_grades(out, col, os.path.join(folder, "score_sheet.csv"), kpath, sha256_file(kpath))
        # anything frozen that changes stops the later steps
        for name in ("manifest.csv", "inventory.csv", "episode_table.csv", "key_grade.csv", "videos.csv"):
            path = os.path.join(priv, name)
            saved = open(path, "rb").read()
            open(path, "a").write("\n")
            expect_error(cmd_merge, ns(out=os.path.join(tmp, "t2.csv"), **both))
            expect_error(cmd_check, ns(plan=plan_path, private=priv)) if name in ("manifest.csv", "inventory.csv") else None
            open(path, "wb").write(saved)
        # refusing to overwrite
        expect_error(issue, [], grade, os.path.join(priv, "x.csv"), None, priv, run, stub)

        # the rules of section 4 on a second download
        shutil.rmtree(run)
        del secret[:]
        names = [n for *_, n in planned]
        task_of = {n: t for _, t, _, _, n in planned}
        sysfirst, unscored, discarded, relabel, word, gone, novideo, server, twice = (
            names[i] for i in (0, 4, 8, 12, 16, 20, 24, 28, 32))
        idx, uid_of = 0, {}
        for name in names:
            if name == gone:
                continue
            idx += 1
            first = {sysfirst: "System", unscored: None, discarded: "Discarded", word: "Rescored by hand",
                     server: "System", twice: "System"}.get(name, "Fail")
            uid_of[name] = attempt(idx, task_of[name], name, first, cams=() if name == novideo else CAMERAS,
                                   final="Success" if name == relabel else None)
            if name in (sysfirst, discarded, server):
                idx += 1
                attempt(idx, task_of[name], name, "Success")
            if name == sysfirst:
                idx += 1
                attempt(idx, task_of[name], name, "Fail")
            if name == twice:                         # two attempts that are not scored, then a success
                idx += 1
                attempt(idx, task_of[name], name, "System")
                idx += 1
                attempt(idx, task_of[name], name, "Success")
        attempt(idx + 1, "other-task", "zzz", "Success")
        priv2 = os.path.join(tmp, "private2")
        quiet(cmd_manifest, ns(run_dir=run, plan=plan_path, private=priv2))
        m2path = os.path.join(priv2, "manifest.csv")
        man = read_csv(m2path, MANIFEST_COLS)
        assert len(man) == 96

        def of(name):
            return [(r["counts"], r["primary"], r["reason"]) for r in sorted(
                (r for r in read_csv(m2path, MANIFEST_COLS) if r["endpoint"] == name), key=lambda r: int(r["created_ts_ns"]))]
        assert of(sysfirst) == [("0", "", "not scored: System"), ("1", "success", ""), ("0", "", "later attempt")]
        assert of(discarded) == [("0", "", "not scored: Discarded"), ("1", "success", "")]
        assert of(unscored) == [("0", "", "not scored: UNSCORED")]
        assert of(word) == [("0", "", "not scored: Rescored by hand")]
        assert of(relabel) == [("1", "success", "")]                     # the final label replaces the operator's Fail
        assert of("zzz") == [("0", "", "not an episode of the plan")]
        check = lambda: cmd_check(ns(plan=plan_path, private=priv2))
        quiet(check)

        def tamper(change):
            saved = open(m2path, "rb").read()
            rs = read_csv(m2path, MANIFEST_COLS)
            rs = change(rs) or rs
            write_private(m2path, MANIFEST_COLS, rs, replace=True)
            expect_error(check)
            open(m2path, "wb").write(saved)

        def row(rs, name, k=0):
            return sorted((r for r in rs if r["endpoint"] == name), key=lambda r: int(r["created_ts_ns"]))[k]
        tamper(lambda rs: rs[1:])                                                        # a row is deleted
        def swap(rs):                                                                    # two names are exchanged
            a, b = row(rs, names[1]), row(rs, names[2])
            a["endpoint"], b["endpoint"] = b["endpoint"], a["endpoint"]
        tamper(swap)
        tamper(lambda rs: row(rs, names[1]).update(verdict="Success"))                   # a label is changed
        tamper(lambda rs: row(rs, names[1]).update(primary="success"))                   # an outcome is changed
        tamper(lambda rs: row(rs, names[1]).update(counts="0", primary="", reason="robot fault"))
        tamper(lambda rs: (row(rs, sysfirst, 0).update(counts="0"), row(rs, sysfirst, 1).update(counts="0", primary=""),
                           row(rs, sysfirst, 2).update(counts="1", primary="failure")) and None)   # a later attempt
        tamper(lambda rs: row(rs, names[1]).update(reason=SERVER_FAILURE, note="x"))     # the exception on a scored attempt
        tamper(lambda rs: row(rs, unscored).update(counts="1", primary="failure", reason=SERVER_FAILURE))  # no note
        # the exception: our server failed during an attempt that is not scored
        log = os.path.join(tmp, "policy.log")
        open(log, "w").write("12:00:40 inference worker exited\n")
        over = lambda name, k=0, note="our server stopped answering at 40 s", log=log, evidence="worker exited": \
            cmd_override(ns(plan=plan_path, private=priv2, uid=row(read_csv(m2path, MANIFEST_COLS), name, k)["uid"],
                            note=note, log=log, evidence=evidence))
        empty = os.path.join(tmp, "empty.log")
        open(empty, "w").close()
        expect_error(over, names[1])                                                     # a scored attempt
        expect_error(over, server, 0, " ")                                               # no note
        expect_error(over, server, 0, "it failed", None)                                 # no server log
        expect_error(over, server, 0, "it failed", empty)                                # an empty server log
        expect_error(over, server, 0, "it failed", log, "out of memory")                 # a line the log does not hold
        expect_error(over, server, 0, "it failed", log, " ")                             # no quoted line
        expect_error(over, sysfirst, 2)                                                  # an earlier attempt counts
        assert not os.path.exists(os.path.join(priv2, "exceptions.csv"))                 # a refusal writes nothing
        # two exceptions for one episode: the earlier attempt counts, whichever was entered first
        quiet(over, twice, 1)
        assert of(twice) == [("0", "", "not scored: System"), ("1", "failure", SERVER_FAILURE), ("0", "", "later attempt")]
        quiet(over, twice, 0)
        assert of(twice) == [("1", "failure", SERVER_FAILURE), ("0", "", "later attempt"), ("0", "", "later attempt")]
        quiet(check)
        quiet(over, server)
        assert of(server) == [("1", "failure", SERVER_FAILURE), ("0", "", "later attempt")]
        expect_error(over, server)                                                       # entered already
        quiet(over, unscored)
        assert of(unscored) == [("1", "failure", SERVER_FAILURE)]
        quiet(check)
        tamper(lambda rs: row(rs, word).update(counts="1", primary="failure", reason=SERVER_FAILURE, note="no log"))
        kept_log = os.path.join(priv2, "exceptions", row(read_csv(m2path, MANIFEST_COLS), server)["uid"] + ".log")
        open(kept_log, "a").write("changed\n")
        expect_error(check)                                                              # the kept log was changed
        open(kept_log, "w").write("12:00:40 inference worker exited\n")
        quiet(check)
        epath = os.path.join(priv2, "exceptions.csv")                                    # the quoted line is changed
        saved_exc = open(epath, "rb").read()
        open(epath, "wb").write(saved_exc.replace(b"worker exited", b"worker healthy"))
        expect_error(check)
        open(epath, "wb").write(saved_exc)
        quiet(check)
        # the download and the inventory must stay as they were
        ipath = os.path.join(priv2, "inventory.csv")
        saved = open(ipath, "rb").read()
        open(ipath, "wb").write(saved.replace(b"Fail", b"Success", 1))
        expect_error(check)
        open(ipath, "wb").write(saved)
        victim = os.path.join(run, row(read_csv(m2path, MANIFEST_COLS), names[2])["path"], "edits.jsonl")
        kept = open(victim).read()
        open(victim, "w").write(kept.replace("Fail", "Success"))
        expect_error(check)                                                              # the download was changed
        open(victim, "w").write(kept)
        quiet(check)
        grade2 = os.path.join(tmp, "grade2")
        quiet(cmd_code, ns(plan=plan_path, out=grade2, private=priv2, crop=None), copier=stub)
        expect_error(over, word)                                                         # the manifest is frozen
        t2 = {r["endpoint"]: r for r in read_csv(os.path.join(priv2, "episode_table.csv"), pa.TABLE_COLS)}
        got = lambda name: tuple(t2[name][c] for c in ("judged", "success", "attempts", "video"))
        assert got(sysfirst) == ("1", "1", "3", "1") and got(discarded) == ("1", "1", "2", "1")
        assert got(server) == ("1", "0", "2", "1") and got(unscored) == ("1", "0", "1", "1")
        assert got(relabel) == ("1", "1", "1", "1") and got(word) == ("0", "", "1", "0")
        assert got(gone) == ("0", "", "0", "0") and got(novideo) == ("1", "0", "1", "0")
        assert len(read_csv(os.path.join(grade2, "score_sheet.csv"), SHEET_COLS)) == 87
        first = sorted(int(r["run_index"]) for r in t2.values() if r["task"] == task_of[sysfirst] and r["run_index"])
        assert first[0] == 2 and len(set(first)) == len(first)           # the counted attempt of the first episode ran second
        pa.load_round(os.path.join(priv2, "episode_table.csv"), plan_path, 1, pa.plan_names(plan_path))
        # attempts that the download does not order: none of them counts
        shutil.rmtree(run)
        for i, name in enumerate(names[:3], start=1):
            attempt(i, task_of[name], name, "System", ts=5 + 100 * i)
            attempt(i + 10, task_of[name], name, "Success", ts=5 + 100 * i)
        priv3 = os.path.join(tmp, "private3")
        quiet(cmd_manifest, ns(run_dir=run, plan=plan_path, private=priv3))
        man3 = read_csv(os.path.join(priv3, "manifest.csv"), MANIFEST_COLS)
        assert len(man3) == 6 and all((r["counts"], r["reason"]) == ("0", "attempts cannot be ordered") for r in man3)
        # downloads that are refused outright: nothing is passed over silently
        def refused(build):
            shutil.rmtree(run)
            ep = build()
            expect_error(scan, run)
        def no_meta():
            attempt(1, task_of[names[0]], names[0], "Fail")
            os.remove(os.path.join(run, "attempts", "1", "episodes", "000000000000", "000000000000", "meta.json"))
        refused(no_meta)                                                                 # an episode folder without an id
        def odd_edit():
            attempt(1, task_of[names[0]], names[0], "Fail")
            open(os.path.join(run, "attempts", "1", "episodes", "000000000000", "000000000000", "edits.jsonl"),
                 "a").write(json.dumps({"op": "other", "data": {"eval.outcome": "Success"}}) + "\n")
        refused(odd_edit)                                                                # an edit of another kind
        def set_meta(**kw):
            def build():
                attempt(1, task_of[names[0]], names[0], "Fail")
                mp = os.path.join(run, "attempts", "1", "episodes", "000000000000", "000000000000", "meta.json")
                json.dump({**json.load(open(mp)), **kw}, open(mp, "w"))
            return build
        refused(set_meta(uid=None))                                                      # no id
        refused(set_meta(uid="   "))
        refused(set_meta(uid="abcd1234"))                                                # not 32 hexadecimal characters
        refused(set_meta(uid="G" * 32))
        def twice_key(name):
            def build():
                attempt(1, task_of[names[0]], names[0], "Fail")
                path = os.path.join(run, "attempts", "1", "episodes", "000000000000", "000000000000", name)
                if name == "edits.jsonl":
                    open(path, "w").write('{"op": "other", "op": "set_static", "data": {"eval.outcome": "Fail"}}\n')
                else:
                    text = open(path).read().rstrip()
                    open(path, "w").write(text[:-1] + ', "created_ts_ns": 5}')
            return build
        refused(twice_key("meta.json"))                                                  # a key twice in a record
        refused(twice_key("edits.jsonl"))
        shutil.rmtree(run)                                # a task of the plan under a name that is not in the plan
        attempt(1, task_of[names[0]], names[0] + " ", "Fail")
        expect_error(automatic, scan(run), task_of)
        shutil.rmtree(run)                                # a position of an unexpected form does not stop the scan
        attempt(1, task_of[names[0]], names[0], "Fail")
        sp0 = os.path.join(run, "attempts", "1", "episodes", "000000000000", "000000000000", "static.json")
        json.dump({**json.load(open(sp0)), "eval.meta.episode_position": "--5"}, open(sp0, "w"))
        assert list(automatic(scan(run), task_of).values()) == [("1", "failure", "")]
        refused(set_meta(created_ts_ns=-5))                                              # a negative start time
        shutil.rmtree(run)                                # a folder without statics is listed and cannot count
        attempt(1, task_of[names[0]], names[0], "Success")
        attempt(2, task_of[names[1]], names[1], "Success")
        os.remove(os.path.join(run, "attempts", "1", "episodes", "000000000000", "000000000000", "static.json"))
        bare = scan(run)
        assert [(r["endpoint"], r["verdict"], r["verdict_source"]) for r in bare] == \
            [("", "UNSCORED", "no statics"), (names[1], "Success", "eval.outcome")]
        assert sorted(v[2] for v in automatic(bare, task_of).values()) == ["", "no statics"]
        # a folder without statics whose edits name a task and an endpoint: never counts, and takes no exception
        shutil.rmtree(run)
        attempt(1, task_of[names[0]], names[0], None)
        ep0 = os.path.join(run, "attempts", "1", "episodes", "000000000000", "000000000000")
        os.remove(os.path.join(ep0, "static.json"))
        open(os.path.join(ep0, "edits.jsonl"), "w").write(json.dumps(
            {"op": "set_static", "data": {"eval.task_id": task_of[names[0]], "inference.policy.label": names[0]}}) + "\n")
        priv5 = os.path.join(tmp, "private5")
        quiet(cmd_manifest, ns(run_dir=run, plan=plan_path, private=priv5))
        m5 = read_csv(os.path.join(priv5, "manifest.csv"), MANIFEST_COLS)
        assert [(r["endpoint"], r["counts"], r["reason"]) for r in m5] == [(names[0], "0", "no statics")]
        expect_error(cmd_override, ns(plan=plan_path, private=priv5, uid=m5[0]["uid"], note="it failed", log=log,
                                      evidence="worker exited"))
        shutil.rmtree(run)
        attempt(1, task_of[names[40]], names[0], "Fail")                                 # a plan name under another task
        expect_error(cmd_manifest, ns(run_dir=run, plan=plan_path, private=os.path.join(tmp, "private4")))
        video = real_video_test(tmp)
    print("selftest OK: 90 coded and 18 re-coded episodes, no private string in the grader's folders, a leaking "
          "video step is caught, random processing order, fresh codes, frozen crop, the 18 match prereg_analysis.py "
          "regrade, key and table consistent, merge and score-sheet checks, freeze, overwrite stop, the rules of "
          "section 4 (verdict words, final label, repeated attempts, the server-failure exception with its log), "
          "manifest and download tampering refused, changed source video refused, unordered attempts do not count, "
          "incomplete or inconsistent downloads refused; " + video)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("manifest"); p.add_argument("run_dir"); p.add_argument("--plan", required=True)
    p.add_argument("--private"); p.set_defaults(fn=cmd_manifest)
    p = sub.add_parser("override"); p.add_argument("--plan", required=True); p.add_argument("--uid", required=True)
    p.add_argument("--note", required=True); p.add_argument("--log", required=True)
    p.add_argument("--evidence", required=True, help="a line quoted from the log that shows the failure")
    p.add_argument("--private")
    p.set_defaults(fn=cmd_override)
    p = sub.add_parser("check"); p.add_argument("--plan", required=True); p.add_argument("--private")
    p.set_defaults(fn=cmd_check)
    p = sub.add_parser("contact"); p.add_argument("--plan", required=True); p.add_argument("--out", required=True)
    p.add_argument("--private"); p.set_defaults(fn=cmd_contact)
    p = sub.add_parser("code"); p.add_argument("--plan", required=True); p.add_argument("--out", required=True)
    p.add_argument("--private"); p.add_argument("--crop", action="append"); p.set_defaults(fn=cmd_code)
    p = sub.add_parser("regrade"); p.add_argument("--plan", required=True); p.add_argument("--out", required=True)
    p.add_argument("--private"); p.set_defaults(fn=cmd_regrade)
    p = sub.add_parser("merge"); p.add_argument("--plan", required=True); p.add_argument("--sheet", required=True)
    p.add_argument("--resheet", required=True); p.add_argument("--private"); p.add_argument("--out", required=True)
    p.set_defaults(fn=cmd_merge)
    sub.add_parser("selftest").set_defaults(fn=selftest)
    args = ap.parse_args()
    try:
        args.fn(args)
    except CodingError as e:
        sys.exit(f"CODING ERROR: {e}")
    except pa.TableError as e:
        sys.exit(f"TABLE ERROR: {e}")


if __name__ == "__main__":
    main()
