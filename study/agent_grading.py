#!/usr/bin/env python3
"""Step grading of the coded episodes by language models (an addition to the registered plan; see Deviations).

The models get what the human grader gets, reduced to still frames: the coded folder of an episode, its task
name and the registered step rubric. They get no episode id, no endpoint name, no verdict and no other episode.

  frames GRADE_DIR FRAMES_DIR
        For every coded folder of GRADE_DIR writes FRAMES_DIR/<code>/sheet_NN.jpg and frames.json (the number
        of sheets and the time printed on the last row). A sheet holds up to 3 rows.
        A row is one moment: the wrist camera, exterior camera 1 and exterior camera 2, side by side, with the
        time printed on the row. Rows are 60 frames apart (2 s at the rig's 30 frames a second), from frame 0,
        and the last row is the last frame of each camera.
  grade GRADER FRAMES_DIR SHEET OUT_DIR [--tasks FILE] [--jobs N]
        Grades every row of the blank score sheet SHEET, one independent request per episode, and writes
        OUT_DIR/score_sheet.csv (same rows and order, with step and note) and OUT_DIR/log.jsonl.
        GRADER is one of the names in GRADERS. An episode already in log.jsonl is not asked again.
  prompt TASK
        Prints the request text for one task.

An answer counts only if it has the required form and names the time printed on the row marked "end". That
time is the check that the model saw the images: a model that did not get them cannot name it. A request is
repeated, at most twice, only if it gave no answer that counts (a technical failure). It is never repeated
because of the step or the note of an answer. An episode without an answer that counts gets no grade.
"""
import argparse
import base64
import concurrent.futures
import csv
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request

STEP = 60          # frames between rows
FPS = 30           # frames a second on the rig; the files themselves are stamped faster
ROWS = 3           # rows a sheet
TILE = (640, 360)
CAMERAS = (("wrist.mp4", "wrist camera"), ("exterior_1.mp4", "exterior camera 1"),
           ("exterior_2.mp4", "exterior camera 2"))
SHEET_COLS = ["order", "code", "task", "step", "note"]

GRADERS = {
    "gpt": {"via": "codex", "model": "gpt-6.2-sol", "effort": "medium"},
    "sonnet": {"via": "claude", "model": "claude-sonnet-5-5"},
    "gemini": {"via": "gemini", "model": "gemini-4-neon"},
    "gemini-er": {"via": "gemini", "model": "gemini-robotics-er-2-preview"},
}

TASKS = {  # task name of the score sheet: (target object, receptacle)
    "sponge-in-bowl": ("the sponge", "the bowl"),
    "marker-in-mug": ("the marker", "the mug"),
    "put-spoon-in-mug": ("the spoon", "the mug"),
}

RUBRIC = """Step score: the highest step reached, from 0 to 4. The target object is the sponge, the marker or the spoon; the receptacle is the bowl or the mug.

1. Any part of the gripper touches the target object.
2. The target object is held: it moves with the closed gripper.
3. The target object is lifted: while held, it touches nothing but the gripper.
4. At the end of the episode the target object rests in the receptacle and the gripper does not hold it:
   - the sponge lies on the inner surface of the bowl, not only on the rim;
   - the marker or spoon has its lower end inside the mug.

How steps are scored:

- Steps 1 to 3 count if they happen at any time. Step 4 is judged on the end state and counts even if steps 2 and 3 were not seen.
- An episode in which the gripper never touches the target object scores 0, unless step 4 holds.
- When a grader is unsure between two steps, the lower step is scored."""

SCHEMA = {"type": "object",
          "properties": {"end_time_s": {"type": "integer"}, "step": {"type": "integer", "minimum": 0, "maximum": 4},
                         "note": {"type": "string"}},
          "required": ["end_time_s", "step", "note"], "additionalProperties": False}


def request_text(task, tasks, n_sheets):
    target, receptacle = tasks[task]
    return f"""You grade one episode of a robot arm that was asked to do a task on a table. You see still frames of the episode's videos, not the videos.

Task: {task}. In this episode the target object is {target} and the receptacle is {receptacle}.

The frames: {n_sheets} image(s), in order of time. Each image holds up to 3 rows. A row is one moment of the episode, with its time printed at the left: the wrist camera, then exterior camera 1, then exterior camera 2. Rows are 2 seconds apart. The last row of the last image is marked "end" and shows the end of the episode.

{RUBRIC}

Look at all images. Then answer with a JSON object and nothing else: "end_time_s" is the whole number of seconds printed on the row marked "end", "step" is the step score as an integer from 0 to 4, and "note" is one sentence that says what you saw that decides the score."""


# ---------- frames ----------

def camera_frames(path):
    """The frames of a video at 0, STEP, 2*STEP, ... and its last frame, as (index, image)."""
    import av
    out, last = [], None
    with av.open(path) as c:
        for i, f in enumerate(c.decode(video=0)):
            last = (i, f)
            if i % STEP == 0:
                out.append((i, f.to_image()))
    if last is None:
        raise SystemExit(f"{path}: no frame")
    return out, (last[0], last[1].to_image())


def cmd_frames(args):
    from PIL import Image, ImageDraw, ImageFont
    font = ImageFont.load_default(size=30)
    small = ImageFont.load_default(size=22)
    head = 34
    codes = sorted(d for d in os.listdir(args.grade_dir) if os.path.isdir(os.path.join(args.grade_dir, d)))
    total = 0
    for code in codes:
        cams = [camera_frames(os.path.join(args.grade_dir, code, name)) for name, _ in CAMERAS]
        n = min(len(c[0]) for c in cams)                      # moments that every camera has
        rows = [(i * STEP / FPS, [c[0][i][1] for c in cams], False) for i in range(n)]
        end_index = max(c[1][0] for c in cams)
        if end_index % STEP != 0 or end_index // STEP >= n:   # the last frame is not already a row
            rows.append((end_index / FPS, [c[1][1] for c in cams], True))
        else:
            rows[-1] = (rows[-1][0], rows[-1][1], True)
        out_dir = os.path.join(args.frames_dir, code)
        os.makedirs(out_dir, exist_ok=False)
        for s in range(0, len(rows), ROWS):
            part = rows[s:s + ROWS]
            sheet = Image.new("RGB", (TILE[0] * 3, head + TILE[1] * len(part)), "black")
            d = ImageDraw.Draw(sheet)
            for k, (_, label) in enumerate(CAMERAS):
                d.text((k * TILE[0] + 8, 4), label, fill="white", font=small)
            for r, (t, imgs, is_end) in enumerate(part):
                for k, im in enumerate(imgs):
                    sheet.paste(im.convert("RGB").resize(TILE, Image.LANCZOS), (k * TILE[0], head + r * TILE[1]))
                text = f"t = {t:.0f} s" + (" (end)" if is_end else "")
                box = d.textbbox((8, head + r * TILE[1] + 6), text, font=font)
                d.rectangle((box[0] - 6, box[1] - 4, box[2] + 6, box[3] + 4), fill="black")
                d.text((8, head + r * TILE[1] + 6), text, fill="yellow", font=font)
            sheet.save(os.path.join(out_dir, f"sheet_{s // ROWS + 1:02d}.jpg"), quality=90)
            total += 1
        json.dump({"sheets": (len(rows) + ROWS - 1) // ROWS, "end_time_s": int(f"{rows[-1][0]:.0f}")},
                  open(os.path.join(out_dir, "frames.json"), "w"))
    print(f"wrote {total} sheets for {len(codes)} coded folders")


# ---------- graders ----------

def parse_answer(text, end_time_s):
    """The answer as (step, note), or None if it does not count: not of the required form, or the time of the
    row marked "end" is not the one printed."""
    try:
        a = text if isinstance(text, dict) else json.loads(text[text.index("{"):text.rindex("}") + 1])
        step, note = a["step"], a["note"]
        if type(step) is int and 0 <= step <= 4 and isinstance(note, str) and type(a["end_time_s"]) is int \
                and a["end_time_s"] == end_time_s:
            return step, " ".join(note.split())
    except (ValueError, KeyError, TypeError):
        pass
    return None


def ask_gemini(g, text, images):
    key = open(os.path.expanduser("~/.config/gemini/api_key")).read().strip()
    parts = [{"text": text}] + [{"inline_data": {"mime_type": "image/jpeg",
                                                 "data": base64.b64encode(open(p, "rb").read()).decode()}}
                                for p in images]
    body = {"contents": [{"role": "user", "parts": parts}],
            "generationConfig": {"responseMimeType": "application/json",
                                 "responseSchema": {"type": "OBJECT", "required": ["end_time_s", "step", "note"],
                                                    "properties": {"end_time_s": {"type": "INTEGER"},
                                                                   "step": {"type": "INTEGER"},
                                                                   "note": {"type": "STRING"}}}}}
    req = urllib.request.Request(
        f"https://generativelanguage.googleapis.com/v1beta/models/{g['model']}:generateContent",
        data=json.dumps(body).encode(), headers={"x-goog-api-key": key, "content-type": "application/json"})
    try:
        d = json.load(urllib.request.urlopen(req, timeout=600))
    except urllib.error.HTTPError as e:
        return None, {"error": f"HTTP {e.code}"}
    except OSError as e:
        return None, {"error": type(e).__name__}
    try:
        out = "".join(p.get("text", "") for p in d["candidates"][0]["content"]["parts"] if not p.get("thought"))
    except (KeyError, IndexError):
        return None, {"error": "no candidate"}
    return out, {"model_version": d.get("modelVersion"), "usage": d.get("usageMetadata")}


def ask_codex(g, text, images):
    with tempfile.TemporaryDirectory() as tmp:
        schema, last = os.path.join(tmp, "schema.json"), os.path.join(tmp, "last.txt")
        json.dump(SCHEMA, open(schema, "w"))
        cmd = ["codex", "exec", "-m", g["model"], "-c", f'model_reasoning_effort="{g["effort"]}"',
               "-s", "read-only", "--ephemeral", "--skip-git-repo-check", "--output-schema", schema, "-o", last]
        for p in images:
            cmd += ["-i", p]
        cmd += ["--", text + "\n\nThe images are attached. Do not run any command and do not read any file."]
        try:
            r = subprocess.run(cmd, cwd=tmp, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=1200)
        except subprocess.TimeoutExpired:
            return None, {"error": "timeout"}
        out = open(last).read() if os.path.isfile(last) else None
        return out, {"returncode": r.returncode}


def ask_claude(g, text, images):
    listing = "\n".join(images)
    prompt = (text + "\n\nThe images are these files. Read every one of them with the Read tool, in this order, "
              "before you answer. Read no other file.\n" + listing)
    with tempfile.TemporaryDirectory() as tmp:
        cmd = ["claude", "-p", prompt, "--model", g["model"], "--tools", "Read", "--allowedTools", "Read",
               "--output-format", "json", "--json-schema", json.dumps(SCHEMA), "--no-session-persistence",
               "--setting-sources", "", "--strict-mcp-config", "--disable-slash-commands",
               "--system-prompt", "You are a careful grader of robot videos. You answer only in the form asked for.",
               "--add-dir", os.path.dirname(images[0])]
        try:
            r = subprocess.run(cmd, cwd=tmp, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=1800)
        except subprocess.TimeoutExpired:
            return None, {"error": "timeout"}
    try:
        d = json.loads(r.stdout)
    except ValueError:
        return None, {"returncode": r.returncode, "error": "no JSON result"}
    info = {"returncode": r.returncode, "turns": d.get("num_turns"), "usage": d.get("usage"),
            "models": sorted(d.get("modelUsage") or {})}
    out = d.get("structured_output")
    return (out if out is not None else d.get("result")), info


ASK = {"gemini": ask_gemini, "codex": ask_codex, "claude": ask_claude}


def grade_one(g, row, frames_dir, tasks):
    folder = os.path.abspath(os.path.join(frames_dir, row["code"]))
    images = [os.path.join(folder, f) for f in sorted(os.listdir(folder)) if f.endswith(".jpg")]
    meta = json.load(open(os.path.join(folder, "frames.json")))
    if meta["sheets"] != len(images):
        raise SystemExit("a folder of frames does not hold the sheets that were written")
    text = request_text(row["task"], tasks, len(images))
    tries = []
    for _ in range(3):
        out, info = ASK[g["via"]](g, text, images)
        answer = parse_answer(out, meta["end_time_s"]) if out is not None else None
        tries.append(info)
        if answer:
            break
    return {"code": row["code"], "task": row["task"], "images": len(images), "model": g["model"],
            "step": answer[0] if answer else None, "note": answer[1] if answer else "",
            "requests": len(tries), "info": tries, "request_sha256": hashlib.sha256(text.encode()).hexdigest()}


def cmd_grade(args):
    g = GRADERS[args.grader]
    tasks = dict(TASKS)
    if args.tasks:
        tasks.update({k: tuple(v) for k, v in json.load(open(args.tasks)).items()})
    rows = list(csv.DictReader(open(args.sheet, newline="")))
    if not rows or list(rows[0]) != SHEET_COLS:
        raise SystemExit("the score sheet does not have the expected columns")
    os.makedirs(args.out_dir, exist_ok=True)
    log_path = os.path.join(args.out_dir, "log.jsonl")
    done = {}
    if os.path.isfile(log_path):
        for line in open(log_path):
            r = json.loads(line)
            if r["step"] is not None:
                done[r["code"]] = r
    todo = [r for r in rows if r["code"] not in done]
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as pool, open(log_path, "a") as log:
        for r in pool.map(lambda row: grade_one(g, row, args.frames_dir, tasks), todo):
            log.write(json.dumps(r) + "\n")
            log.flush()
            if r["step"] is not None:
                done[r["code"]] = r
    missing = [r["code"] for r in rows if r["code"] not in done]
    with open(os.path.join(args.out_dir, "score_sheet.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=SHEET_COLS)
        w.writeheader()
        for r in rows:
            a = done.get(r["code"])
            w.writerow({"order": r["order"], "code": r["code"], "task": r["task"],
                        "step": "" if a is None else a["step"], "note": "" if a is None else a["note"]})
    again = sum(1 for r in done.values() if r["requests"] > 1)
    print(f"{args.grader} ({g['model']}): graded {len(done)} of {len(rows)} episodes, without an answer "
          f"{len(missing)}, asked more than once {again}; score sheet sha256 "
          f"{hashlib.sha256(open(os.path.join(args.out_dir, 'score_sheet.csv'), 'rb').read()).hexdigest()}")


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("frames"); a.add_argument("grade_dir"); a.add_argument("frames_dir")
    a = sub.add_parser("grade"); a.add_argument("grader", choices=sorted(GRADERS)); a.add_argument("frames_dir")
    a.add_argument("sheet"); a.add_argument("out_dir"); a.add_argument("--tasks"); a.add_argument("--jobs", type=int, default=2)
    a = sub.add_parser("prompt"); a.add_argument("task")
    args = p.parse_args()
    if args.cmd == "frames":
        cmd_frames(args)
    elif args.cmd == "grade":
        cmd_grade(args)
    else:
        print(request_text(args.task, TASKS, 16))


if __name__ == "__main__":
    main()
