#!/usr/bin/env python3
"""A local viewer for the human grader of the step score.

It serves the grader's folder (coded videos and the blank score sheet) to a browser, shows the three videos of
one coded episode side by side, and writes the grades to a copy of the score sheet. It reads nothing but the
grader's folder and its own output folder. It knows no episode id, no endpoint name, no arm and no verdict.

    grade_server.py --grade GRADE_DIR --out OUT_DIR [--host H ...] [--port P]

GRADE_DIR  the grader's folder: score_sheet.csv and one folder per code with wrist.mp4, exterior_1.mp4,
           exterior_2.mp4. It is only read.
OUT_DIR    score_sheet.csv (the rows of the blank sheet, with the steps and notes entered so far) and
           journal.jsonl (one line per saved grade, with the time).

Episodes are graded in the order of the sheet: a grade can be saved for the first episode without a grade, or
changed for an earlier one. Standard library only.
"""
import argparse
import csv
import hashlib
import io
import json
import os
import re
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

SHEET_COLS = ["order", "code", "task", "step", "note"]
CAMERAS = ["wrist", "exterior_1", "exterior_2"]
STEPS = ("0", "1", "2", "3", "4")
# target object and receptacle of each task (section 4 of the registration)
TASKS = {
    "sponge-in-bowl": ("sponge", "bowl"),
    "marker-in-mug": ("marker", "mug"),
    "put-spoon-in-mug": ("spoon", "mug"),
}
# section 4 of the registration, word for word
RUBRIC = {
    "intro": "The highest step reached, from 0 to 4. The target object is the sponge, the marker or the spoon; "
             "the receptacle is the bowl or the mug.",
    "steps": [
        "Any part of the gripper touches the target object.",
        "The target object is held: it moves with the closed gripper.",
        "The target object is lifted: while held, it touches nothing but the gripper.",
        "At the end of the episode the target object rests in the receptacle and the gripper does not hold it: "
        "the sponge lies on the inner surface of the bowl, not only on the rim; the marker or spoon has its "
        "lower end inside the mug.",
    ],
    "rules": [
        "Steps 1 to 3 count if they happen at any time.",
        "Step 4 is judged on the end state and counts even if steps 2 and 3 were not seen.",
        "An episode in which the gripper never touches the target object scores 0, unless step 4 holds.",
        "When a grader is unsure between two steps, the lower step is scored.",
    ],
}
CODE_RE = re.compile(r"^[0-9A-Za-z_-]{1,32}$")
NOTE_MAX = 500


def sheet_bytes(rows):
    """The score sheet as blind_coding.py writes it (csv module defaults, CRLF line ends)."""
    buf = io.StringIO(newline="")
    w = csv.DictWriter(buf, fieldnames=SHEET_COLS)
    w.writeheader()
    for r in rows:
        w.writerow({c: r[c] for c in SHEET_COLS})
    return buf.getvalue().encode("utf-8")


def read_sheet(path):
    with open(path, newline="", encoding="utf-8") as f:
        rd = csv.DictReader(f)
        if rd.fieldnames != SHEET_COLS:
            raise SystemExit(f"{path}: header is not {','.join(SHEET_COLS)}")
        rows = [dict(r) for r in rd]
    for r in rows:
        if any(r.get(c) is None for c in SHEET_COLS):
            raise SystemExit(f"{path}: a row has too few fields")
    return rows


class Store:
    def __init__(self, grade_dir, out_dir):
        self.grade_dir = os.path.abspath(grade_dir)
        self.out_dir = os.path.abspath(out_dir)
        self.lock = threading.Lock()
        blank_path = os.path.join(self.grade_dir, "score_sheet.csv")
        blank = read_sheet(blank_path)
        with open(blank_path, "rb") as f:
            raw = f.read()
        if sheet_bytes(blank) != raw:
            raise SystemExit("the score sheet does not come back byte for byte when written again; not starting")
        if not blank:
            raise SystemExit("the score sheet has no rows")
        if [r["order"] for r in blank] != [str(i) for i in range(1, len(blank) + 1)]:
            raise SystemExit("the order column is not 1..N")
        codes = [r["code"] for r in blank]
        if len(set(codes)) != len(codes) or not all(CODE_RE.match(c) for c in codes):
            raise SystemExit("a code is repeated or has an unexpected form")
        for c in codes:
            for cam in CAMERAS:
                if not os.path.isfile(os.path.join(self.grade_dir, c, cam + ".mp4")):
                    raise SystemExit(f"a video is missing in folder {c}")
        os.makedirs(self.out_dir, mode=0o700, exist_ok=True)
        self.sheet_path = os.path.join(self.out_dir, "score_sheet.csv")
        self.journal_path = os.path.join(self.out_dir, "journal.jsonl")
        rows = blank
        if os.path.exists(self.sheet_path):
            rows = read_sheet(self.sheet_path)
            if [(r["order"], r["code"], r["task"]) for r in rows] != [(r["order"], r["code"], r["task"]) for r in blank]:
                raise SystemExit(f"{self.sheet_path}: its rows are not those of the blank sheet; not starting")
        seen_blank = False
        for r in rows:
            r["step"] = (r["step"] or "").strip()
            if r["step"] == "":
                seen_blank = True
            elif r["step"] not in STEPS:
                raise SystemExit("a saved step is not 0 to 4")
            elif seen_blank:
                raise SystemExit("a grade follows an episode without a grade; the sheet is filled in its order")
        self.rows = rows
        self.codes = set(codes)

    def n_graded(self):
        return sum(1 for r in self.rows if r["step"] != "")

    def state(self):
        raw = sheet_bytes(self.rows)
        return {
            "rows": self.rows,
            "graded": self.n_graded(),
            "total": len(self.rows),
            "sheet_sha256": hashlib.sha256(raw).hexdigest(),
            "sheet_path": self.sheet_path,
        }

    def save(self, order, step, note):
        with self.lock:
            if not isinstance(order, int) or not 1 <= order <= len(self.rows):
                return "no such row"
            if step not in STEPS:
                return "the step must be 0 to 4"
            first_open = self.n_graded() + 1  # rows are filled in order, so this is the first without a grade
            if order > first_open:
                return "an earlier episode has no grade yet"
            note = " ".join(str(note or "").split())[:NOTE_MAX]
            row = self.rows[order - 1]
            was = row["step"]
            row["step"], row["note"] = step, note
            tmp = self.sheet_path + ".tmp"
            with open(tmp, "wb") as f:
                f.write(sheet_bytes(self.rows))
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, self.sheet_path)
            os.chmod(self.sheet_path, 0o600)
            with open(self.journal_path, "a", encoding="utf-8") as f:
                f.write(json.dumps({"time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "order": order,
                                    "code": row["code"], "step": step, "note": note,
                                    "action": "change" if was != "" else "grade", "before": was}) + "\n")
            os.chmod(self.journal_path, 0o600)
            return None


class Handler(BaseHTTPRequestHandler):
    server_version = "grade"
    protocol_version = "HTTP/1.1"
    store = None

    def log_message(self, fmt, *args):
        pass

    def send_body(self, code, body, ctype, extra=None):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def send_json(self, code, obj):
        self.send_body(code, json.dumps(obj).encode("utf-8"), "application/json")

    def do_HEAD(self):
        self.do_GET()

    def do_GET(self):
        path = self.path.split("?", 1)[0]
        if path == "/":
            return self.send_body(200, PAGE.encode("utf-8"), "text/html; charset=utf-8")
        if path == "/api/state":
            st = self.store.state()
            st.update({"cameras": CAMERAS, "tasks": TASKS, "rubric": RUBRIC})
            return self.send_json(200, st)
        m = re.match(r"^/video/([^/]+)/([a-z0-9_]+)$", path)
        if m and m.group(1) in self.store.codes and m.group(2) in CAMERAS:
            return self.send_video(os.path.join(self.store.grade_dir, m.group(1), m.group(2) + ".mp4"))
        self.send_body(404, b"not found", "text/plain")

    def send_video(self, fpath):
        size = os.path.getsize(fpath)
        start, end, code = 0, size - 1, 200
        rng = self.headers.get("Range")
        if rng:
            m = re.match(r"^bytes=(\d*)-(\d*)$", rng.strip())
            if not m or (m.group(1) == "" and m.group(2) == ""):
                return self.send_body(416, b"", "text/plain", {"Content-Range": f"bytes */{size}"})
            if m.group(1) == "":
                start = max(0, size - int(m.group(2)))
            else:
                start = int(m.group(1))
                if m.group(2) != "":
                    end = min(end, int(m.group(2)))
            if start > end or start >= size:
                return self.send_body(416, b"", "text/plain", {"Content-Range": f"bytes */{size}"})
            code = 206
        self.send_response(code)
        self.send_header("Content-Type", "video/mp4")
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(end - start + 1))
        self.send_header("Cache-Control", "private, max-age=86400")
        if code == 206:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.end_headers()
        if self.command == "HEAD":
            return
        try:
            with open(fpath, "rb") as f:
                f.seek(start)
                left = end - start + 1
                while left > 0:
                    chunk = f.read(min(262144, left))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    left -= len(chunk)
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True

    def do_POST(self):
        if self.path != "/api/grade":
            return self.send_body(404, b"not found", "text/plain")
        if (self.headers.get("Content-Type") or "").split(";")[0].strip() != "application/json":
            return self.send_json(400, {"error": "json only"})
        try:
            n = int(self.headers.get("Content-Length") or 0)
            if not 0 < n <= 65536:
                raise ValueError
            req = json.loads(self.rfile.read(n))
            order, step, note = req["order"], str(req["step"]), req.get("note", "")
        except (ValueError, KeyError, TypeError):
            return self.send_json(400, {"error": "bad request"})
        err = self.store.save(order, step, note)
        if err:
            return self.send_json(409, {"error": err})
        self.send_json(200, self.store.state())


class Server(ThreadingHTTPServer):
    daemon_threads = True

    def handle_error(self, request, client_address):
        if isinstance(sys.exc_info()[1], (ConnectionError, TimeoutError)):
            return  # the browser closed the connection
        super().handle_error(request, client_address)


PAGE = r"""<!DOCTYPE html>
<html lang="ko">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Step grading</title>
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
  .videos.focus .cam.big { grid-row: 1 / span 2; grid-column: 1; }
  .cam { position:relative; background:#000; border:1px solid var(--line); border-radius:6px; overflow:hidden;
         aspect-ratio:16/9; cursor:zoom-in; }
  .videos.focus .cam.big { cursor:zoom-out; }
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
  .btn:focus-visible, .step:focus-visible, .cell:focus-visible, input:focus-visible
     { outline:2px solid var(--accent); outline-offset:2px; }
  .cols { display:grid; grid-template-columns: minmax(420px, 1.25fr) minmax(360px, 1fr); gap:16px;
          margin-top:12px; }
  @media (max-width: 1000px) { .cols { grid-template-columns: 1fr; } .videos { grid-template-columns: 1fr; } }
  .panel { background:var(--panel); border:1px solid var(--line); border-radius:8px; padding:12px 14px; }
  .panel h2 { margin:0 0 8px; font-size:13px; font-weight:600; color:var(--dim); letter-spacing:.02em; }
  .steps { display:grid; gap:6px; }
  .step { display:grid; grid-template-columns: 42px 1fr; align-items:center; gap:10px; text-align:left;
          background:transparent; border:1px solid var(--line); border-radius:6px; padding:7px 10px;
          cursor:pointer; }
  .step:hover { border-color:var(--dim); }
  .step .n { font-size:22px; font-weight:700; text-align:center; font-variant-numeric: tabular-nums; }
  .step .t { color:var(--dim); font-size:13.5px; }
  .step.sel { border-color:var(--accent); background:rgba(124,196,255,.10); }
  .step.sel .t { color:var(--ink); }
  .noterow { display:flex; gap:8px; margin-top:10px; }
  .noterow input { flex:1; background:var(--bg); border:1px solid var(--line); border-radius:6px;
                   padding:8px 10px; }
  .save { background:var(--accent); color:#0b1520; border:0; border-radius:6px; padding:8px 16px;
          font-weight:600; cursor:pointer; }
  .save:disabled { opacity:.4; cursor:not-allowed; }
  .msg { min-height:1.4em; margin-top:8px; color:var(--dim); }
  .msg.err { color:#ff8a80; }
  .msg.ok { color:var(--ok); }
  .rules { margin:8px 0 0; padding-left:18px; color:var(--dim); font-size:13.5px; }
  .rules li { margin:2px 0; }
  .intro { color:var(--dim); font-size:13.5px; margin:0 0 6px; }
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
  <span class="title">Step grading</span>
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
      <h2>이 에피소드의 점수 (도달한 가장 높은 단계)</h2>
      <div class="steps" id="steps"></div>
      <div class="noterow">
        <input id="note" maxlength="500" placeholder="메모 (선택)" autocomplete="off">
        <button class="save" id="save" disabled>저장하고 다음 (Enter)</button>
      </div>
      <div class="msg" id="msg"></div>
      <div class="keys">
        <kbd>0</kbd>–<kbd>4</kbd> 점수 · <kbd>Enter</kbd> 저장하고 다음 · <kbd>Space</kbd> 재생/정지 ·
        <kbd>←</kbd><kbd>→</kbd> 2초 · <kbd>,</kbd><kbd>.</kbd> 1프레임 · <kbd>E</kbd> 끝 장면 ·
        <kbd>R</kbd> 처음부터 · 영상을 누르면 크게 보기
      </div>
    </div>
    <div class="panel">
      <h2>등록된 채점 기준 (원문)</h2>
      <p class="intro" id="intro"></p>
      <ul class="rules" id="rules"></ul>
      <h2 style="margin-top:14px">진행 (채점표 순서)</h2>
      <div class="strip" id="strip"></div>
    </div>
  </div>
  <div class="panel done-banner" id="done">
    <strong>모든 에피소드에 점수가 저장되었습니다.</strong>
    <div>채점표: <code id="dpath"></code></div>
    <div>SHA-256: <code id="dsha"></code></div>
  </div>
</main>
<script>
"use strict";
const FAST = 100 / 30;            // the videos are stamped at 100 fps for 30 fps capture
const SPEEDS = [0.5, 1, 2, FAST]; // in units of real time
const $ = id => document.getElementById(id);
let S = null, cur = 0, sel = null, dirty = false, vids = [], speed = 1, busy = false;

function esc(s) { const d = document.createElement("span"); d.textContent = s; return d.innerHTML; }
function firstOpen() { return Math.min(S.graded, S.total - 1); }
function dur() { let d = 0; for (const v of vids) if (isFinite(v.duration)) d = Math.max(d, v.duration); return d; }
function fmt(t) { return (t * FAST).toFixed(1) + " s"; }

async function api(path, body) {
  const r = await fetch(path, body ? {method: "POST", headers: {"Content-Type": "application/json"},
                                      body: JSON.stringify(body)} : {cache: "no-store"});
  const j = await r.json();
  if (!r.ok) throw new Error(j.error || r.statusText);
  return j;
}

function buildStatic() {
  const box = $("videos");
  S.cameras.forEach((cam, i) => {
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

  const texts = ["The gripper never touches the target object."].concat(S.rubric.steps);
  $("steps").innerHTML = texts.map((t, n) =>
    `<button class="step" data-n="${n}"><span class="n">${n}</span><span class="t">${esc(t)}</span></button>`).join("");
  $("steps").querySelectorAll(".step").forEach(b => b.addEventListener("click", () => pick(b.dataset.n)));
  $("intro").textContent = S.rubric.intro;
  $("rules").innerHTML = S.rubric.rules.map(r => `<li>${esc(r)}</li>`).join("");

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

function pick(n) {
  sel = String(n); dirty = true;
  $("steps").querySelectorAll(".step").forEach(b => b.classList.toggle("sel", b.dataset.n === sel));
  $("save").disabled = false;
}

function show(i, autoplay) {
  cur = i;
  const r = S.rows[i];
  $("task").textContent = r.task;
  const o = S.tasks[r.task];
  $("objs").textContent = o ? `target object: the ${o[0]} · receptacle: the ${o[1]}` : "";
  S.cameras.forEach((cam, k) => { vids[k].src = `video/${encodeURIComponent(r.code)}/${cam}`; vids[k].load(); });
  vids.forEach(v => { v.playbackRate = speed / FAST; });
  sel = r.step !== "" ? r.step : null; dirty = false;
  $("steps").querySelectorAll(".step").forEach(b => b.classList.toggle("sel", b.dataset.n === sel));
  $("note").value = r.note || "";
  $("save").disabled = sel === null;
  $("save").textContent = r.step !== "" ? "수정 저장하고 다음 (Enter)" : "저장하고 다음 (Enter)";
  if (r.step !== "") setMsg(`이미 저장된 점수 ${r.step}. 바꾸려면 다시 고르고 저장하세요.`, "");
  else setMsg("", "");
  $("seek").value = 0;
  paint();
  if (autoplay) vids.forEach(v => v.play().catch(() => {}));
}

function paint() {
  $("count").textContent = `순서 ${S.rows[cur].order} / ${S.total} · 저장됨 ${S.graded} · 코드 ${S.rows[cur].code}`;
  const open = S.graded;
  $("strip").innerHTML = S.rows.map((r, i) => {
    const cls = ["cell"];
    if (r.step !== "") cls.push("done"); else if (i === open) cls.push("next");
    if (i === cur) cls.push("cur");
    const can = r.step !== "" || i === open;
    return `<button class="${cls.join(" ")}" data-i="${i}" ${can ? "" : "disabled"} title="순서 ${r.order}">${r.order}</button>`;
  }).join("");
  $("strip").querySelectorAll(".cell:not([disabled])").forEach(b =>
    b.addEventListener("click", () => go(+b.dataset.i)));
  const all = S.graded === S.total;
  $("done").style.display = all ? "block" : "none";
  if (all) { $("dpath").textContent = S.sheet_path; $("dsha").textContent = S.sheet_sha256; }
}

function go(i) {
  if (i === cur) return;
  if (dirty && !confirm("저장하지 않은 선택이 있습니다. 버리고 이동할까요?")) return;
  show(i, false);
}
function setMsg(t, cls) { const m = $("msg"); m.textContent = t; m.className = "msg " + cls; }

async function save() {
  if (sel === null || busy) return;
  busy = true; $("save").disabled = true;
  const i = cur;
  try {
    const st = await api("api/grade", {order: +S.rows[i].order, step: sel, note: $("note").value});
    Object.assign(S, st);
    dirty = false;
    if (i + 1 < S.total) show(i + 1 <= S.graded ? i + 1 : firstOpen(), true);
    else { show(i, false); setMsg("저장했습니다. 마지막 에피소드입니다.", "ok"); }
  } catch (e) {
    setMsg("저장하지 못했습니다: " + e.message, "err");
    $("save").disabled = false;
  } finally { busy = false; }
}

function onKey(e) {
  if (e.ctrlKey || e.metaKey || e.altKey) return;
  const inNote = document.activeElement === $("note");
  if (e.key === "Enter") { e.preventDefault(); save(); return; }
  if (inNote) { if (e.key === "Escape") $("note").blur(); return; }
  if (document.activeElement === $("seek") && (e.key === "ArrowLeft" || e.key === "ArrowRight")) return;
  switch (e.key) {
    case "0": case "1": case "2": case "3": case "4": pick(e.key); break;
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
  } catch (e) { document.body.textContent = "채점 서버에서 상태를 읽지 못했습니다: " + e.message; }
})();
</script>
</body>
</html>
"""


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--grade", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--host", action="append")
    ap.add_argument("--port", type=int, default=8642)
    args = ap.parse_args()
    store = Store(args.grade, args.out)
    Handler.store = store
    servers = []
    for h in args.host or ["127.0.0.1"]:
        srv = Server((h, args.port), Handler)
        servers.append(srv)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
    print(f"serving {len(store.rows)} rows, {store.n_graded()} with a grade, on "
          + ", ".join(f"{h}:{args.port}" for h in (args.host or ["127.0.0.1"])), flush=True)
    try:
        threading.Event().wait()
    except KeyboardInterrupt:
        pass
    for s in servers:
        s.shutdown()


if __name__ == "__main__":
    sys.exit(main())
