#!/usr/bin/env python3
"""A local viewer for the grader's guess of the arm and, for an episode graded below 4, the cause of the failure.

Not a registered procedure. It collects the sheet named in the Deviations entry "the day of the key, open
choices fixed, and descriptions added" of PREREGISTRATION.md (parts C4 and C5). It serves the coded folder of
the first grading to a browser, as `grade_server.py` does (which must sit in the same folder), and writes a
sheet of its own. It reads the grader's folder, the filled score sheet of the first grading and its own output
folder, and nothing else. It knows no episode id, no endpoint name, no arm and no verdict.

    guess_server.py --grade GRADE_DIR --first FIRST_SHEET --out OUT_DIR [--host H ...] [--port P]
    guess_server.py selftest

GRADE_DIR    the grader's folder of the first grading: the blank score sheet and one folder per code. Only read.
FIRST_SHEET  the filled score sheet of the first grading. Only read. It says which episodes were graded below 4:
             for those a cause is asked, for the others none can be entered.
OUT_DIR      guess_sheet.csv (order, code, task, guess, sure, basis, cause, note), journal.jsonl and a lock
             file: only one server can have an output folder open.

For every episode, in the order of the sheet: a guess of the arm (droid, polaris or mix; one must be given), how
sure (1, 2 or 3), and what the guess rests on (motion, outcome, both, neither). For an episode graded below 4:
one cause, the first of the list that applies.

The guess comes first and cannot be changed once it is saved. Only then does the page say whether the episode
was graded below 4, and ask for the cause; the browser is not told this for an episode without a saved guess.
The next episode opens when the entry of the one before is complete. A cause can be changed later.

The cause column of the sheet, and the journal, show which episodes were graded below 4. The preparer does not
open them before the key is opened; the server prints no count of them. Standard library only.
"""
import argparse
import csv
import fcntl
import hashlib
import io
import json
import os
import re
import sys
import tempfile
import threading
import time
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import grade_server as gs  # noqa: E402

GUESS_COLS = ["order", "code", "task", "guess", "sure", "basis", "cause", "note"]
ARMS = ("droid", "polaris", "mix")
SURE = ("1", "2", "3")
BASES = ("motion", "outcome", "both", "neither")
# part C5 of the entry, word for word; the number is what the sheet holds
CAUSES = (
    ("1", "Another object", "the gripper grasped or carried an object that is not the target."),
    ("2", "Missed the receptacle", "the target was released or dropped at or above the receptacle and did not "
                                   "end in it."),
    ("3", "Dropped on the way", "the target was held and left the gripper away from the receptacle."),
    ("4", "Held at the end", "the target was still in the gripper when the recording ended."),
    ("5", "No grasp", "the gripper touched the target and never held it."),
    ("6", "No touch", "the gripper never touched the target."),
    ("7", "Cannot tell", ""),
)
CAUSE_IDS = tuple(c[0] for c in CAUSES)
# what the page shows beside the words above; the grader reads Korean
GLOSS = {
    "arms": {"droid": "기본 체크포인트", "polaris": "PolaRiS 체크포인트", "mix": "혼합"},
    "sure": {"1": "낮음", "2": "중간", "3": "높음"},
    "bases": {"motion": "움직임", "outcome": "결과", "both": "둘 다", "neither": "근거 없음"},
    "causes": {"1": "다른 물체를 잡거나 옮김", "2": "용기 위나 옆에서 놓았으나 들어가지 않음",
               "3": "옮기는 중에 용기에서 떨어진 곳에 떨어뜨림", "4": "끝날 때까지 쥐고 있음",
               "5": "닿았으나 잡지 못함", "6": "닿지 못함", "7": "판단 불가"},
}


def sheet_bytes(rows):
    buf = io.StringIO(newline="")
    w = csv.DictWriter(buf, fieldnames=GUESS_COLS)
    w.writeheader()
    for r in rows:
        w.writerow({c: r[c] for c in GUESS_COLS})
    return buf.getvalue().encode("utf-8")


def read_guess_sheet(path):
    with open(path, newline="", encoding="utf-8") as f:
        rd = csv.DictReader(f)
        if rd.fieldnames != GUESS_COLS:
            raise SystemExit(f"{path}: header is not {','.join(GUESS_COLS)}")
        rows = [dict(r) for r in rd]
    if any(r.get(c) is None for r in rows for c in GUESS_COLS):
        raise SystemExit(f"{path}: a row has too few fields")
    return rows


def check_entry(guess, sure, basis, cause, below):
    """None, or what is wrong with one entry. below: the episode's first grade is below 4."""
    if guess not in ARMS:
        return "the guess must be droid, polaris or mix"
    if sure not in SURE:
        return "how sure must be 1, 2 or 3"
    if basis not in BASES:
        return "what the guess rests on must be motion, outcome, both or neither"
    if below and cause not in CAUSE_IDS:
        return "an episode graded below 4 needs a cause from 1 to 7"
    if not below and cause != "":
        return "an episode graded 4 has no cause"
    return None


class Store:
    def __init__(self, grade_dir, first_sheet, out_dir):
        self.grade_dir = os.path.abspath(grade_dir)
        self.out_dir = os.path.abspath(out_dir)
        self.lock = threading.Lock()
        blank = gs.read_sheet(os.path.join(self.grade_dir, "score_sheet.csv"))
        if not blank:
            raise SystemExit("the score sheet has no rows")
        if [r["order"] for r in blank] != [str(i) for i in range(1, len(blank) + 1)]:
            raise SystemExit("the order column is not 1..N")
        codes = [r["code"] for r in blank]
        if len(set(codes)) != len(codes) or not all(gs.CODE_RE.match(c) for c in codes):
            raise SystemExit("a code is repeated or has an unexpected form")
        self.codes = set(codes)
        for c in codes:
            for cam in gs.CAMERAS:
                if not os.path.isfile(os.path.join(self.grade_dir, c, cam + ".mp4")):
                    raise SystemExit("a video is missing in a coded folder")
        ident = lambda rows: [(r["order"], r["code"], r["task"]) for r in rows]
        first = gs.read_sheet(first_sheet)
        if ident(first) != ident(blank):
            raise SystemExit("the first score sheet does not hold the rows of the blank sheet; not starting")
        steps = [(r["step"] or "").strip() for r in first]
        if any(s not in gs.STEPS for s in steps):
            raise SystemExit("the first score sheet has a step that is missing or not 0 to 4; not starting")
        self.below = [s != "4" for s in steps]
        os.makedirs(self.out_dir, mode=0o700, exist_ok=True)
        # one writer for an output folder: a second server on the same folder would hold rows of its own and
        # could save a guess again after the first one has shown whether the episode was graded below 4
        self.lock_file = open(os.path.join(self.out_dir, "lock"), "w")
        try:
            fcntl.flock(self.lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            self.lock_file.close()
            raise SystemExit("another guess server has this output folder open; not starting")
        try:
            self._load(blank, ident)
        except BaseException:
            self.close()
            raise

    def close(self):
        """Gives the output folder free for another server."""
        if not self.lock_file.closed:
            fcntl.flock(self.lock_file, fcntl.LOCK_UN)
            self.lock_file.close()

    def _load(self, blank, ident):
        self.sheet_path = os.path.join(self.out_dir, "guess_sheet.csv")
        self.journal_path = os.path.join(self.out_dir, "journal.jsonl")
        rows = [{"order": r["order"], "code": r["code"], "task": r["task"], "guess": "", "sure": "", "basis": "",
                 "cause": "", "note": ""} for r in blank]
        if os.path.exists(self.sheet_path):
            rows = read_guess_sheet(self.sheet_path)
            if ident(rows) != ident(blank):
                raise SystemExit(f"{self.sheet_path}: its rows are not those of the blank sheet; not starting")
        state = 0  # 0: complete rows so far; 1: a row with a guess that still lacks its cause; 2: rows without entry
        for r, below in zip(rows, self.below):
            for c in ("guess", "sure", "basis", "cause"):
                r[c] = (r[c] or "").strip()
            if r["guess"] == "":
                if r["sure"] or r["basis"] or r["cause"]:
                    raise SystemExit("a saved row has no guess but other entries")
                state = 2
                continue
            if state != 0:
                raise SystemExit("an entry follows an episode whose entry is not complete; the sheet is filled in its order")
            if below and r["cause"] == "":
                if check_entry(r["guess"], r["sure"], r["basis"], CAUSE_IDS[0], below):
                    raise SystemExit("a saved row has an entry that is not allowed")
                state = 1
            elif check_entry(r["guess"], r["sure"], r["basis"], r["cause"], below):
                raise SystemExit("a saved row has an entry that is not allowed")
        self.rows = rows

    def complete(self, i):
        r = self.rows[i]
        return r["guess"] != "" and (not self.below[i] or r["cause"] != "")

    def n_done(self):
        return sum(1 for i in range(len(self.rows)) if self.complete(i))

    def state(self):
        raw = sheet_bytes(self.rows)
        # whether a cause is asked is told only for an episode whose guess is saved
        return {"rows": self.rows, "ask": [self.below[i] if r["guess"] != "" else None for i, r in enumerate(self.rows)],
                "done": self.n_done(), "total": len(self.rows),
                "sheet_sha256": hashlib.sha256(raw).hexdigest(), "sheet_path": self.sheet_path}

    def _write(self, order, new, record):
        """Writes the sheet with row `order` replaced by `new`. The rows in memory change only after the file on
        disk has been replaced, so a failed write leaves both as they were."""
        rows = [dict(r) for r in self.rows]
        rows[order - 1] = new
        tmp = self.sheet_path + ".tmp"
        try:
            with open(tmp, "wb") as f:
                f.write(sheet_bytes(rows))
                f.flush()
                os.fsync(f.fileno())
            os.chmod(tmp, 0o600)
            os.replace(tmp, self.sheet_path)
        except OSError:
            return "the sheet could not be written; nothing was saved"
        self.rows = rows
        try:
            with open(self.journal_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(dict(record, time=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), order=order,
                                        code=new["code"])) + "\n")
            os.chmod(self.journal_path, 0o600)
        except OSError:
            return "the entry was saved, but the journal could not be written"
        return None

    def _row(self, order):
        if not isinstance(order, int) or isinstance(order, bool) or not 1 <= order <= len(self.rows):
            return None
        return self.rows[order - 1]

    def save_guess(self, order, guess, sure, basis, note):
        """The guess of the first episode without one. It cannot be changed afterwards."""
        with self.lock:
            row = self._row(order)
            if row is None:
                return "no such row"
            if row["guess"] != "":
                return "the guess of this episode is saved and cannot be changed"
            if any(not self.complete(i) for i in range(order - 1)):
                return "an earlier episode has no complete entry yet"
            err = check_entry(guess, sure, basis, CAUSE_IDS[0] if self.below[order - 1] else "", self.below[order - 1])
            if err:
                return err
            note = " ".join(str(note or "").split())[:gs.NOTE_MAX]
            new = dict(row, guess=guess, sure=sure, basis=basis, cause="", note=note)
            return self._write(order, new, {"action": "guess", "guess": guess, "sure": sure, "basis": basis, "note": note})

    def save_cause(self, order, cause):
        """The cause of an episode graded below 4 whose guess is saved. It can be changed."""
        with self.lock:
            row = self._row(order)
            if row is None:
                return "no such row"
            if row["guess"] == "":
                return "the guess comes first"
            if not self.below[order - 1]:
                return "an episode graded 4 has no cause"
            if cause not in CAUSE_IDS:
                return "the cause must be a number from 1 to 7"
            return self._write(order, dict(row, cause=cause),
                               {"action": "change cause" if row["cause"] else "cause", "cause": cause, "before": row["cause"]})


class Handler(gs.Handler):
    server_version = "guess"
    store = None

    def do_GET(self):
        path = self.path.split("?", 1)[0]
        if path == "/":
            return self.send_body(200, PAGE.encode("utf-8"), "text/html; charset=utf-8")
        if path == "/api/state":
            st = self.store.state()
            st.update({"cameras": gs.CAMERAS, "tasks": gs.TASKS, "arms": ARMS, "sure": SURE, "bases": BASES,
                       "causes": [list(c) for c in CAUSES], "gloss": GLOSS})
            return self.send_json(200, st)
        m = re.match(r"^/video/([^/]+)/([a-z0-9_]+)$", path)
        if m and m.group(1) in self.store.codes and m.group(2) in gs.CAMERAS:
            return self.send_video(os.path.join(self.store.grade_dir, m.group(1), m.group(2) + ".mp4"))
        self.send_body(404, b"not found", "text/plain")

    def do_POST(self):
        if self.path not in ("/api/guess", "/api/cause"):
            return self.send_body(404, b"not found", "text/plain")
        if (self.headers.get("Content-Type") or "").split(";")[0].strip() != "application/json":
            return self.send_json(400, {"error": "json only"})
        try:
            n = int(self.headers.get("Content-Length") or 0)
            if not 0 < n <= 65536:
                raise ValueError
            req = json.loads(self.rfile.read(n))
            order = req["order"]
            if self.path == "/api/guess":
                err = self.store.save_guess(order, str(req["guess"]), str(req["sure"]), str(req["basis"]),
                                            req.get("note", ""))
            else:
                err = self.store.save_cause(order, str(req["cause"]))
        except (ValueError, KeyError, TypeError):
            return self.send_json(400, {"error": "bad request"})
        if err:
            return self.send_json(409, {"error": err})
        self.send_json(200, self.store.state())


PAGE = r"""<!DOCTYPE html>
<html lang="ko">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Arm guess</title>
<style>
  :root { --bg:#14161a; --panel:#1d2026; --line:#2c313a; --ink:#e8eaed; --dim:#9aa3af; --accent:#7cc4ff;
          --ok:#4fb477; --warn:#e0b050; }
  * { box-sizing: border-box; }
  html, body { margin:0; background:var(--bg); color:var(--ink);
               font: 15px/1.45 system-ui, -apple-system, "Noto Sans KR", "Malgun Gothic", sans-serif; }
  button, input { font: inherit; color: inherit; }
  header { display:flex; align-items:center; gap:16px; padding:10px 16px; border-bottom:1px solid var(--line);
           flex-wrap:wrap; }
  header .title { font-weight:600; }
  header .task { font-size:17px; font-weight:600; color:var(--accent); }
  header .objs { color:var(--dim); }
  header .count { margin-left:auto; font-variant-numeric: tabular-nums; }
  main { padding:12px 16px 24px; max-width:1900px; margin:0 auto; }
  .videos { display:grid; grid-template-columns:repeat(3, 1fr); gap:8px; }
  .videos.focus { grid-template-columns: 3fr 1fr; grid-template-rows: auto 1fr; align-items: start; }
  .videos.focus .cam.big { grid-row: 1 / span 2; grid-column: 1; cursor:zoom-out; }
  .cam { position:relative; background:#000; border:1px solid var(--line); border-radius:6px; overflow:hidden;
         aspect-ratio:16/9; cursor:zoom-in; }
  .cam video { width:100%; height:100%; display:block; object-fit:contain; background:#000; }
  .cam .tag { position:absolute; left:8px; top:6px; padding:1px 7px; border-radius:4px; font-size:12px;
              background:rgba(0,0,0,.6); color:#fff; pointer-events:none; }
  .bar { display:flex; align-items:center; gap:10px; margin:10px 0 4px; flex-wrap:wrap; }
  .bar input[type=range] { flex:1; min-width:240px; accent-color:var(--accent); }
  .time { font-variant-numeric: tabular-nums; min-width:150px; color:var(--dim); }
  .btn { background:var(--panel); border:1px solid var(--line); border-radius:6px; padding:6px 12px;
         cursor:pointer; }
  .btn:hover { border-color:var(--dim); }
  .btn.on { border-color:var(--accent); color:var(--accent); }
  .btn:focus-visible, .opt:focus-visible, .cell:focus-visible, input:focus-visible
     { outline:2px solid var(--accent); outline-offset:2px; }
  .cols { display:grid; grid-template-columns: minmax(420px, 1fr) minmax(420px, 1fr); gap:16px; margin-top:12px; }
  @media (max-width: 1000px) { .cols { grid-template-columns: 1fr; } .videos { grid-template-columns: 1fr; } }
  .panel { background:var(--panel); border:1px solid var(--line); border-radius:8px; padding:12px 14px; }
  .panel h2 { margin:12px 0 6px; font-size:13px; font-weight:600; color:var(--dim); letter-spacing:.02em; }
  .panel h2:first-child { margin-top:0; }
  .row { display:flex; gap:6px; flex-wrap:wrap; }
  .opt { flex:1; min-width:110px; text-align:left; background:transparent; border:1px solid var(--line);
         border-radius:6px; padding:7px 10px; cursor:pointer; }
  .opt:hover { border-color:var(--dim); }
  .opt:disabled { cursor:default; opacity:.75; }
  .opt .k { font-weight:700; }
  .opt .g { display:block; color:var(--dim); font-size:12.5px; }
  .opt.sel { border-color:var(--accent); background:rgba(124,196,255,.10); }
  .opt.sel .g { color:var(--ink); }
  .causes { display:grid; gap:5px; }
  .causes .opt { display:grid; grid-template-columns: 30px 1fr; gap:8px; align-items:start; }
  .causes .n { font-size:18px; font-weight:700; text-align:center; }
  .hint { color:var(--dim); font-size:13px; margin:0 0 6px; }
  .noterow { display:flex; gap:8px; margin-top:12px; }
  .noterow input { flex:1; background:var(--bg); border:1px solid var(--line); border-radius:6px; padding:8px 10px; }
  .save { background:var(--accent); color:#0b1520; border:0; border-radius:6px; padding:8px 16px;
          font-weight:600; cursor:pointer; }
  .save:disabled { opacity:.4; cursor:not-allowed; }
  .msg { min-height:1.4em; margin-top:8px; color:var(--dim); }
  .msg.err { color:#ff8a80; }
  .msg.ok { color:var(--ok); }
  .strip { display:grid; grid-template-columns: repeat(30, 1fr); gap:3px; margin-top:6px; }
  .cell { height:20px; border-radius:3px; border:1px solid var(--line); background:transparent;
          font-size:10px; color:var(--dim); padding:0; cursor:default; font-variant-numeric: tabular-nums; }
  .cell.done { background:#2f5f43; border-color:#2f5f43; color:#d7f0e0; cursor:pointer; }
  .cell.next { border-color:var(--warn); color:var(--warn); cursor:pointer; }
  .cell.cur { outline:2px solid var(--accent); outline-offset:1px; }
  .keys { color:var(--dim); font-size:12.5px; margin-top:10px; }
  kbd { background:var(--bg); border:1px solid var(--line); border-radius:4px; padding:0 5px; font-size:12px;
        font-family: ui-monospace, monospace; }
  .done-banner { display:none; margin-top:12px; border-color:var(--ok); }
  .done-banner code { word-break:break-all; }
</style>
</head>
<body>
<header>
  <span class="title">Arm guess</span>
  <span class="task" id="task"></span>
  <span class="objs" id="objs"></span>
  <span class="count" id="count"></span>
</header>
<main>
  <div class="videos" id="videos"></div>
  <div class="bar">
    <button class="btn" id="play" title="Space">재생</button>
    <input type="range" id="seek" min="0" max="1000" value="0" step="1" aria-label="위치">
    <span class="time" id="time"></span>
    <span id="speeds"></span>
    <button class="btn" id="back" title=",">◀ 1프레임</button>
    <button class="btn" id="fwd" title=".">1프레임 ▶</button>
    <button class="btn" id="end" title="E">끝 장면</button>
  </div>
  <div class="cols">
    <div class="panel">
      <h2>1. 어느 팔인가 (하나를 반드시 고릅니다. 저장한 뒤에는 바꿀 수 없습니다)</h2>
      <div class="row" id="arms"></div>
      <h2>2. 얼마나 확신하는가</h2>
      <div class="row" id="sure"></div>
      <h2>3. 추측의 근거</h2>
      <div class="row" id="bases"></div>
      <div class="noterow">
        <input id="note" maxlength="500" placeholder="메모 (선택)" autocomplete="off">
        <button class="save" id="save" disabled>추측 저장</button>
      </div>
      <div class="msg" id="msg"></div>
      <div class="keys">
        <kbd>Enter</kbd> 저장하고 다음 · <kbd>Space</kbd> 재생/정지 · <kbd>←</kbd><kbd>→</kbd> 2초 ·
        <kbd>,</kbd><kbd>.</kbd> 1프레임 · <kbd>E</kbd> 끝 장면 · <kbd>R</kbd> 처음부터 · 영상을 누르면 크게 보기
      </div>
    </div>
    <div class="panel">
      <div id="causebox" style="display:none">
        <h2>4. 실패 원인 (첫 채점이 4 미만인 에피소드)</h2>
        <p class="hint">The first of this list that applies. 목록에서 위에서부터 처음으로 해당하는 것 하나.</p>
        <div class="causes" id="causes"></div>
      </div>
      <div id="nocause" class="hint" style="display:none">첫 채점이 4인 에피소드입니다. 원인은 적지 않습니다.</div>
      <div id="waitcause" class="hint">추측을 저장하면, 이 에피소드에 실패 원인을 적어야 하는지 여기에 나옵니다.</div>
      <h2 style="margin-top:14px">진행 (채점표 순서)</h2>
      <div class="strip" id="strip"></div>
    </div>
  </div>
  <div class="panel done-banner" id="done">
    <strong>모든 에피소드가 저장되었습니다.</strong>
    <div>기록지: <code id="dpath"></code></div>
    <div>SHA-256: <code id="dsha"></code></div>
  </div>
</main>
<script>
"use strict";
const FAST = 100 / 30;            // the videos are stamped at 100 fps for 30 fps capture
const SPEEDS = [0.5, 1, 2, FAST]; // in units of real time
const $ = id => document.getElementById(id);
let S = null, cur = 0, pickd = {guess: null, sure: null, basis: null, cause: null}, dirty = false, vids = [],
    speed = 1, busy = false;

function esc(s) { const d = document.createElement("span"); d.textContent = s; return d.innerHTML; }
function firstOpen() { return Math.min(S.done, S.total - 1); }
function dur() { let d = 0; for (const v of vids) if (isFinite(v.duration)) d = Math.max(d, v.duration); return d; }
function fmt(t) { return (t * FAST).toFixed(1) + " s"; }

async function api(path, body) {
  const r = await fetch(path, body ? {method: "POST", headers: {"Content-Type": "application/json"},
                                      body: JSON.stringify(body)} : {cache: "no-store"});
  const j = await r.json();
  if (!r.ok) throw new Error(j.error || r.statusText);
  return j;
}

function group(id, field, items) {
  $(id).innerHTML = items.map(it =>
    `<button class="opt" data-v="${esc(it.v)}">${it.n ? `<span class="n">${esc(it.n)}</span>` : ""}` +
    `<span><span class="k">${esc(it.k)}</span>${it.t ? " " + esc(it.t) : ""}<span class="g">${esc(it.g)}</span></span></button>`).join("");
  $(id).querySelectorAll(".opt").forEach(b => b.addEventListener("click", () => choose(field, b.dataset.v)));
}

function buildStatic() {
  const box = $("videos");
  S.cameras.forEach(cam => {
    const d = document.createElement("div");
    d.className = "cam";
    d.innerHTML = `<video muted playsinline preload="auto"></video><span class="tag">${esc(cam)}</span>`;
    d.addEventListener("click", () => {
      const was = d.classList.contains("big");
      box.querySelectorAll(".cam").forEach(c => c.classList.remove("big"));
      box.classList.toggle("focus", !was);
      if (!was) d.classList.add("big");
    });
    box.appendChild(d);
    vids.push(d.querySelector("video"));
  });
  vids[0].addEventListener("timeupdate", tick);
  vids[0].addEventListener("loadedmetadata", tick);
  vids[0].addEventListener("ended", () => { vids.forEach(v => v.pause()); playLabel(); });
  vids[0].addEventListener("play", playLabel);
  vids[0].addEventListener("pause", playLabel);

  group("arms", "guess", S.arms.map(a => ({v: a, k: a, g: S.gloss.arms[a]})));
  group("sure", "sure", S.sure.map(a => ({v: a, k: a, g: S.gloss.sure[a]})));
  group("bases", "basis", S.bases.map(a => ({v: a, k: a, g: S.gloss.bases[a]})));
  group("causes", "cause", S.causes.map(c => ({v: c[0], n: c[0], k: c[1] + (c[2] ? ":" : ""), t: c[2], g: S.gloss.causes[c[0]]})));

  $("speeds").innerHTML = SPEEDS.map((s, i) =>
    `<button class="btn" data-i="${i}">${s === FAST ? "3.3×" : s + "×"}${s === 1 ? " 실제 속도" : ""}</button>`).join(" ");
  $("speeds").querySelectorAll("button").forEach(b => b.addEventListener("click", () => setSpeed(SPEEDS[+b.dataset.i])));
  const saved = parseFloat(localStorage.getItem("grade.speed"));
  setSpeed(SPEEDS.includes(saved) ? saved : 1);

  $("play").addEventListener("click", toggle);
  $("seek").addEventListener("input", () => seekTo($("seek").value / 1000 * dur()));
  $("back").addEventListener("click", () => stepFrame(-1));
  $("fwd").addEventListener("click", () => stepFrame(1));
  $("end").addEventListener("click", toEnd);
  $("save").addEventListener("click", save);
  $("note").addEventListener("input", () => { dirty = true; });
  document.addEventListener("keydown", onKey);
  window.addEventListener("beforeunload", e => { if (dirty) { e.preventDefault(); e.returnValue = ""; } });
  setInterval(sync, 200);
}

function setSpeed(s) {
  speed = s;
  localStorage.setItem("grade.speed", String(s));
  vids.forEach(v => { v.playbackRate = s / FAST; v.defaultPlaybackRate = s / FAST; });
  $("speeds").querySelectorAll("button").forEach(b => b.classList.toggle("on", SPEEDS[+b.dataset.i] === s));
}
function playLabel() { $("play").textContent = vids[0].paused ? "재생" : "정지"; }
function toggle() {
  if (vids[0].paused) {
    if (vids[0].ended || vids[0].currentTime >= dur() - 0.02) seekTo(0);
    vids.forEach(v => { v.playbackRate = speed / FAST; v.play().catch(() => {}); });
  } else vids.forEach(v => v.pause());
}
function seekTo(t) {
  t = Math.max(0, Math.min(t, dur()));
  vids.forEach(v => { if (isFinite(v.duration)) v.currentTime = Math.min(t, Math.max(0, v.duration - 0.005)); });
  tick();
}
function stepFrame(k) { vids.forEach(v => v.pause()); seekTo(vids[0].currentTime + k * 0.01); }
function toEnd() { vids.forEach(v => v.pause()); seekTo(dur()); }
function sync() {
  if (vids[0].paused) return;
  const t = vids[0].currentTime;
  for (const v of vids.slice(1)) {
    if (!isFinite(v.duration) || t >= v.duration) continue;
    if (v.paused && !v.ended) v.play().catch(() => {});
    if (Math.abs(v.currentTime - t) > 0.05) v.currentTime = t;
  }
}
function tick() {
  const d = dur(), t = vids[0].currentTime || 0;
  if (d > 0 && document.activeElement !== $("seek")) $("seek").value = Math.round(t / d * 1000);
  $("time").textContent = d > 0 ? `${fmt(t)} / ${fmt(d)} (실제 시간)` : "";
}

function locked() { return S.rows[cur].guess !== ""; }       // the guess of this episode is saved
function complete() {
  if (!locked()) return pickd.guess !== null && pickd.sure !== null && pickd.basis !== null;
  return S.ask[cur] === true && pickd.cause !== null && pickd.cause !== S.rows[cur].cause;
}
function paintPicks() {
  for (const [id, field] of [["arms", "guess"], ["sure", "sure"], ["bases", "basis"], ["causes", "cause"]])
    $(id).querySelectorAll(".opt").forEach(b => {
      b.classList.toggle("sel", b.dataset.v === pickd[field]);
      if (field !== "cause") b.disabled = locked();
    });
  $("save").disabled = !complete();
}
function choose(field, v) {
  if (field !== "cause" && locked()) return;
  pickd[field] = v; dirty = true; paintPicks();
}

function show(i, autoplay, keepMsg) {
  cur = i;
  const r = S.rows[i];
  $("task").textContent = r.task;
  const o = S.tasks[r.task];
  $("objs").textContent = o ? `target object: the ${o[0]} · receptacle: the ${o[1]}` : "";
  if (!keepMsg) {
    S.cameras.forEach((cam, k) => { vids[k].src = `video/${encodeURIComponent(r.code)}/${cam}`; vids[k].load(); });
    vids.forEach(v => { v.playbackRate = speed / FAST; });
    $("seek").value = 0;
  }
  const has = r.guess !== "";
  pickd = {guess: has ? r.guess : null, sure: has ? r.sure : null, basis: has ? r.basis : null,
           cause: has && r.cause !== "" ? r.cause : null};
  dirty = false;
  // whether a cause is asked is known only after the guess is saved
  $("causebox").style.display = S.ask[i] === true ? "block" : "none";
  $("nocause").style.display = S.ask[i] === false ? "block" : "none";
  $("waitcause").style.display = S.ask[i] === null ? "block" : "none";
  $("note").value = r.note || "";
  $("note").disabled = has;
  $("save").textContent = !has ? "추측 저장 (저장한 뒤에는 바꿀 수 없습니다)"
    : S.ask[i] === true ? (r.cause === "" ? "원인 저장하고 다음 (Enter)" : "원인 수정 저장 (Enter)") : "저장됨";
  if (!keepMsg) setMsg(has ? (S.ask[i] === true && r.cause === "" ? "추측은 저장되었습니다. 실패 원인을 고르세요."
    : "저장된 에피소드입니다. 추측은 바꿀 수 없습니다." + (S.ask[i] === true ? " 원인은 바꿀 수 있습니다." : "")) : "", "");
  paintPicks();
  paint();
  if (autoplay) vids.forEach(v => v.play().catch(() => {}));
}

function rowDone(i) { const r = S.rows[i]; return r.guess !== "" && (S.ask[i] !== true || r.cause !== ""); }
function paint() {
  $("count").textContent = `순서 ${S.rows[cur].order} / ${S.total} · 완료 ${S.done} · 코드 ${S.rows[cur].code}`;
  const open = S.done;
  $("strip").innerHTML = S.rows.map((r, i) => {
    const cls = ["cell"];
    if (rowDone(i)) cls.push("done"); else if (i === open) cls.push("next");
    if (i === cur) cls.push("cur");
    const can = rowDone(i) || i === open;
    return `<button class="${cls.join(" ")}" data-i="${i}" ${can ? "" : "disabled"} title="순서 ${r.order}">${r.order}</button>`;
  }).join("");
  $("strip").querySelectorAll(".cell:not([disabled])").forEach(b =>
    b.addEventListener("click", () => go(+b.dataset.i)));
  const all = S.done === S.total;
  $("done").style.display = all ? "block" : "none";
  if (all) { $("dpath").textContent = S.sheet_path; $("dsha").textContent = S.sheet_sha256; }
}

function go(i) {
  if (i === cur || busy) return;   // no move while a save is under way
  if (dirty && !confirm("저장하지 않은 선택이 있습니다. 버리고 이동할까요?")) return;
  show(i, false);
}
function setMsg(t, cls) { const m = $("msg"); m.textContent = t; m.className = "msg " + cls; }

function next(i) {
  if (i + 1 < S.total) show(i + 1 <= S.done ? i + 1 : firstOpen(), true);
  else { show(i, false); setMsg("저장했습니다. 마지막 에피소드입니다.", "ok"); }
}
async function save() {
  if (!complete() || busy) return;
  busy = true; $("save").disabled = true;
  const i = cur;
  try {
    if (!locked()) {
      if (!confirm(`추측 ${pickd.guess}, 확신 ${pickd.sure}, 근거 ${pickd.basis}. 저장한 뒤에는 바꿀 수 없습니다. 저장할까요?`)) return;
      const st = await api("api/guess", {order: +S.rows[i].order, guess: pickd.guess, sure: pickd.sure,
                                         basis: pickd.basis, note: $("note").value});
      Object.assign(S, st);
      dirty = false;
      if (S.ask[i] === true) {
        show(i, false, cur === i);   // the videos are loaded again if another episode is on the screen
        setMsg("추측을 저장했습니다. 이제 실패 원인을 고르세요.", "ok");
      }
      else next(i);
    } else {
      const st = await api("api/cause", {order: +S.rows[i].order, cause: pickd.cause});
      Object.assign(S, st);
      dirty = false;
      next(i);
    }
  } catch (e) {
    setMsg("저장하지 못했습니다: " + e.message, "err");
  } finally { busy = false; $("save").disabled = !complete(); }
}

function onKey(e) {
  if (e.ctrlKey || e.metaKey || e.altKey) return;
  const inNote = document.activeElement === $("note");
  if (e.key === "Enter") { e.preventDefault(); save(); return; }
  if (inNote) { if (e.key === "Escape") $("note").blur(); return; }
  if (document.activeElement === $("seek") && (e.key === "ArrowLeft" || e.key === "ArrowRight")) return;
  switch (e.key) {
    case " ": e.preventDefault(); toggle(); break;
    case "ArrowLeft": e.preventDefault(); seekTo(vids[0].currentTime - 2 / FAST); break;
    case "ArrowRight": e.preventDefault(); seekTo(vids[0].currentTime + 2 / FAST); break;
    case ",": stepFrame(-1); break;
    case ".": stepFrame(1); break;
    case "e": case "E": toEnd(); break;
    case "r": case "R": seekTo(0); break;
    default: return;
  }
  if (document.activeElement && document.activeElement.tagName === "BUTTON") document.activeElement.blur();
}

(async function () {
  try {
    S = await api("api/state");
    buildStatic();
    show(firstOpen(), false);
  } catch (e) { document.body.textContent = "서버에서 상태를 읽지 못했습니다: " + e.message; }
})();
</script>
</body>
</html>
"""


def selftest(args=None):
    assert check_entry("mix", "2", "both", "", False) is None and check_entry("droid", "1", "motion", "7", True) is None
    for bad in (("stock", "2", "both", "", False), ("mix", "0", "both", "", False), ("mix", "2", "look", "", False),
                ("mix", "2", "both", "3", False), ("mix", "2", "both", "", True), ("mix", "2", "both", "8", True),
                ("", "2", "both", "", False), ("mix", "", "both", "", False)):
        assert check_entry(*bad) is not None, bad
    assert [c[0] for c in CAUSES] == list("1234567") and set(GLOSS["causes"]) == set(CAUSE_IDS)
    assert set(GLOSS["arms"]) == set(ARMS) and set(GLOSS["bases"]) == set(BASES) and set(GLOSS["sure"]) == set(SURE)
    with tempfile.TemporaryDirectory() as tmp:
        grade, out = os.path.join(tmp, "grade"), os.path.join(tmp, "out")
        os.makedirs(grade)
        codes = ["0a1b2c3d", "ffee0011", "12345678", "abcdef01"]
        steps = ["4", "2", "0", "4"]
        blank = [{"order": str(i), "code": c, "task": "marker-in-mug", "step": "", "note": ""}
                 for i, c in enumerate(codes, start=1)]
        open(os.path.join(grade, "score_sheet.csv"), "wb").write(gs.sheet_bytes(blank))
        first = os.path.join(tmp, "first.csv")
        open(first, "wb").write(gs.sheet_bytes([dict(r, step=s, note="a note") for r, s in zip(blank, steps)]))
        for c in codes:
            os.makedirs(os.path.join(grade, c))
            for cam in gs.CAMERAS:
                open(os.path.join(grade, c, cam + ".mp4"), "wb").write(b"0123456789")
        st = Store(grade, first, out)
        assert st.below == [False, True, True, False] and st.n_done() == 0 and st.state()["total"] == 4
        assert st.state()["ask"] == [None, None, None, None]                     # nothing is told before a guess
        assert st.save_guess(2, "mix", "2", "both", "") == "an earlier episode has no complete entry yet"
        assert st.save_cause(1, "3") == "the guess comes first"
        assert st.save_guess(1, "mix", "2", "look", "") is not None and st.n_done() == 0
        assert st.save_guess(1, "mix", "2", "both", "  a   note ") is None and st.n_done() == 1
        assert st.state()["ask"] == [False, None, None, None]
        assert st.save_guess(1, "polaris", "3", "neither", "") == "the guess of this episode is saved and cannot be changed"
        assert st.save_cause(1, "3") == "an episode graded 4 has no cause"
        assert st.save_guess(2, "droid", "1", "motion", "") is None
        assert st.state()["ask"] == [False, True, None, None] and st.n_done() == 1   # its cause is still open
        assert st.save_guess(3, "mix", "1", "both", "") == "an earlier episode has no complete entry yet"
        assert st.save_cause(2, "8") == "the cause must be a number from 1 to 7"
        assert st.save_cause(2, "5") is None and st.n_done() == 2
        assert st.save_cause(2, "4") is None                                     # a cause can be changed
        assert st.save_guess(True, "droid", "1", "motion", "") == "no such row" and st.save_cause(9, "1") == "no such row"
        rows = read_guess_sheet(st.sheet_path)
        assert [r["guess"] for r in rows] == ["mix", "droid", "", ""] and rows[1]["cause"] == "4"
        assert rows[0]["note"] == "a note" and open(st.sheet_path, "rb").read() == sheet_bytes(st.rows)
        assert os.stat(st.sheet_path).st_mode & 0o077 == 0 and os.stat(out).st_mode & 0o077 == 0
        journal = [json.loads(x) for x in open(st.journal_path)]
        assert [j["action"] for j in journal] == ["guess", "guess", "cause", "change cause"] and journal[3]["before"] == "5"
        # a write that fails changes neither the file nor the rows in memory
        kept, real = open(st.sheet_path, "rb").read(), os.replace

        def broken(*a):
            raise OSError("disk full")
        os.replace = broken
        try:
            assert st.save_guess(3, "mix", "3", "outcome", "") == "the sheet could not be written; nothing was saved"
            assert st.save_cause(2, "1") == "the sheet could not be written; nothing was saved"
        finally:
            os.replace = real
        assert st.rows[2]["guess"] == "" and st.rows[1]["cause"] == "4" and st.n_done() == 2
        assert open(st.sheet_path, "rb").read() == kept and len(open(st.journal_path).readlines()) == 4
        try:
            Store(grade, first, out)
            raise AssertionError("a second server on the same output folder was accepted")
        except SystemExit:
            pass
        st.close()
        st2 = Store(grade, first, out)                                           # a new start goes on where it was
        assert st2.n_done() == 2 and st2.state()["sheet_sha256"] == hashlib.sha256(sheet_bytes(st.rows)).hexdigest()
        assert st2.save_guess(3, "mix", "3", "outcome", "") is None
        st2.close()
        st3 = Store(grade, first, out)                                           # also with a cause still open
        assert st3.n_done() == 2 and st3.state()["ask"] == [False, True, True, None]
        assert st3.save_guess(4, "droid", "1", "both", "") == "an earlier episode has no complete entry yet"
        st3.close()
        # no coded folder, first sheet or sheet of this server is ever changed by reading
        assert open(first, "rb").read() == gs.sheet_bytes([dict(r, step=s, note="a note") for r, s in zip(blank, steps)])

        def refused(fn):
            try:
                fn()
            except SystemExit as e:
                assert not any(c in str(e) for c in codes), "an error names a code"
                return True
            return False
        bad_first = os.path.join(tmp, "bad.csv")
        open(bad_first, "wb").write(gs.sheet_bytes([dict(r, step=s) for r, s in zip(blank, ["4", "", "0", "4"])]))
        assert refused(lambda: Store(grade, bad_first, os.path.join(tmp, "o2")))                # a missing grade
        open(bad_first, "wb").write(gs.sheet_bytes([dict(r, step="4") for r in [blank[1], blank[0]] + blank[2:]]))
        assert refused(lambda: Store(grade, bad_first, os.path.join(tmp, "o3")))                # other rows
        kept = open(st.sheet_path, "rb").read()
        assert b"droid,1,motion,4" in kept and b"mix,2,both,,a note" in kept and b"mix,3,outcome,," in kept
        open(st.sheet_path, "wb").write(kept.replace(b"droid,1,motion,4", b"droid,1,motion,"))
        assert refused(lambda: Store(grade, first, out))                    # an entry after a row without its cause
        open(st.sheet_path, "wb").write(kept.replace(b"mix,2,both,,a note", b",,,,"))
        assert refused(lambda: Store(grade, first, out))                                        # a gap before an entry
        open(st.sheet_path, "wb").write(kept.replace(b"mix,2,both,,a note", b"mix,2,both,3,a note"))
        assert refused(lambda: Store(grade, first, out))                                        # a cause for a grade of 4
        open(st.sheet_path, "wb").write(kept)
        os.remove(os.path.join(grade, codes[2], "wrist.mp4"))
        assert refused(lambda: Store(grade, first, out))                                        # a video is missing
        open(os.path.join(grade, codes[2], "wrist.mp4"), "wb").write(b"0123456789")

        # over HTTP, on this machine only
        Handler.store = Store(grade, first, out)
        srv = gs.Server(("127.0.0.1", 0), Handler)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        base = f"http://127.0.0.1:{srv.server_address[1]}"

        def call(path, body=None, ctype="application/json"):
            req = urllib.request.Request(base + path, data=None if body is None else json.dumps(body).encode(),
                                         headers={"Content-Type": ctype} if body is not None else {})
            try:
                with urllib.request.urlopen(req, timeout=10) as r:
                    return r.status, r.read()
            except urllib.error.HTTPError as e:
                return e.code, e.read()
        code, body = call("/api/state")
        state = json.loads(body)
        assert code == 200 and state["done"] == 2 and state["ask"] == [False, True, True, None]
        assert "below" not in state                                 # no list of grades for the episodes to come
        assert len(state["causes"]) == 7 and state["causes"][1][1] == "Missed the receptacle"
        text = body.decode()
        assert '"step"' not in text and "a note\"" not in text.replace('"note": "a note"', "")   # no first grade or its note
        assert call("/")[0] == 200 and b"Arm guess" in call("/")[1]
        assert call(f"/video/{codes[0]}/wrist") == (200, b"0123456789")
        assert call("/video/unknown/wrist")[0] == 404 and call(f"/video/{codes[0]}/../first.csv")[0] == 404
        assert call("/api/guess", {"order": 4, "guess": "mix", "sure": "3", "basis": "outcome"})[0] == 409  # row 3 is open
        assert call("/api/guess", {"order": 3, "guess": "droid", "sure": "3", "basis": "outcome"})[0] == 409  # locked
        code, body = call("/api/cause", {"order": 3, "cause": 6})
        assert code == 200 and json.loads(body)["done"] == 3
        assert call("/api/guess", {"order": 4, "guess": "mix"})[0] == 400
        assert call("/api/guess", {"order": 4, "guess": "mix", "sure": "1", "basis": "both"}, ctype="text/plain")[0] == 400
        assert call("/api/cause", {"order": 4, "cause": "1"})[0] == 409                           # the guess comes first
        code, body = call("/api/guess", {"order": 4, "guess": "droid", "sure": 1, "basis": "neither", "note": "x"})
        final = json.loads(body)
        assert code == 200 and final["done"] == 4 and final["ask"] == [False, True, True, False]
        assert call("/api/cause", {"order": 4, "cause": "1"})[0] == 409                           # graded 4: no cause
        assert final["sheet_sha256"] == hashlib.sha256(open(os.path.join(out, "guess_sheet.csv"), "rb").read()).hexdigest()
        srv.shutdown()
        srv.server_close()
        rows = read_guess_sheet(os.path.join(out, "guess_sheet.csv"))
        Handler.store.close()
        assert [(r["guess"], r["sure"], r["basis"], r["cause"]) for r in rows] == [
            ("mix", "2", "both", ""), ("droid", "1", "motion", "4"), ("mix", "3", "outcome", "6"),
            ("droid", "1", "neither", "")]
    print("selftest ok")


def main():
    if sys.argv[1:2] == ["selftest"]:
        return selftest()
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--grade", required=True)
    ap.add_argument("--first", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--host", action="append")
    ap.add_argument("--port", type=int, default=8643)
    args = ap.parse_args()
    store = Store(args.grade, args.first, args.out)
    Handler.store = store
    servers = []
    for h in args.host or ["127.0.0.1"]:
        srv = gs.Server((h, args.port), Handler)
        servers.append(srv)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
    # the number of episodes that ask for a cause is a count of grades below 4 and is not printed
    print(f"serving {len(store.rows)} rows, {store.n_done()} with an entry, on "
          + ", ".join(f"{h}:{args.port}" for h in (args.host or ["127.0.0.1"])), flush=True)
    try:
        threading.Event().wait()
    except KeyboardInterrupt:
        pass
    for s in servers:
        s.shutdown()


if __name__ == "__main__":
    sys.exit(main())
