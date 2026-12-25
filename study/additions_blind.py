#!/usr/bin/env python3
"""The length of each coded recording, read before the key is opened.

Not a registered analysis. It makes the file named in the Deviations entry "the day of the key, open choices
fixed, and descriptions added" of PREREGISTRATION.md (part C3). It reads nothing but the grader's folder of the
first grading: the blank score sheet and the coded videos. It knows no episode id, no endpoint name, no arm and
no verdict, and it prints the number of folders and the SHA-256 of its file, and nothing else.

    additions_blind.py lengths --grade GRADE_DIR --out FILE
    additions_blind.py selftest

FILE gets one row per code, in the order of the score sheet: code, wrist, exterior_1, exterior_2, each the number
of frames of that video. The number of frames is the number of samples of the video track, read from the sample
size table of the MP4 file (`stsz`). A file that is not a plain MP4 with exactly one video track, that has no
frames, or whose table is shorter than the number of samples it states, stops the script. The samples themselves
are not decoded. The recording length used later is the number of frames of the wrist video divided
by 30. Standard library only.
"""
import argparse
import contextlib
import csv
import hashlib
import io
import os
import re
import struct
import sys
import tempfile

SHEET_COLS = ["order", "code", "task", "step", "note"]
CAMERAS = ["wrist", "exterior_1", "exterior_2"]
LENGTH_COLS = ["code"] + CAMERAS
CODE_RE = re.compile(r"^[0-9A-Za-z_-]{1,32}$")
FPS = 30


class LengthError(Exception):
    pass


def boxes(data, start, end):
    """(type, payload start, payload end) of every box in data[start:end]."""
    pos = start
    while pos < end:
        if end - pos < 8:
            raise LengthError("a box header is cut short")
        size, kind = struct.unpack(">I4s", data[pos:pos + 8])
        head = 8
        if size == 1:
            if end - pos < 16:
                raise LengthError("a box header is cut short")
            size = struct.unpack(">Q", data[pos + 8:pos + 16])[0]
            head = 16
        elif size == 0:
            size = end - pos
        if size < head or pos + size > end:
            raise LengthError("a box does not fit into its parent")
        yield kind, pos + head, pos + size
        pos += size


def child(data, start, end, kind):
    found = [(a, b) for k, a, b in boxes(data, start, end) if k == kind]
    if len(found) != 1:
        raise LengthError(f"expected one {kind.decode()} box, found {len(found)}")
    return found[0]


def frame_count(data):
    """The number of samples of the only video track of an MP4 file."""
    if any(k in (b"moof", b"mvex") for k, _, _ in boxes(data, 0, len(data))):
        raise LengthError("the file is fragmented")
    moov = child(data, 0, len(data), b"moov")
    if any(k == b"mvex" for k, _, _ in boxes(data, *moov)):
        raise LengthError("the file is fragmented")
    counts = []
    for k, a, b in boxes(data, *moov):
        if k != b"trak":
            continue
        mdia = child(data, a, b, b"mdia")
        h0, h1 = child(data, *mdia, b"hdlr")
        if h1 - h0 < 12:
            raise LengthError("a handler box is cut short")
        if data[h0 + 8:h0 + 12] != b"vide":
            continue
        stbl = child(data, *child(data, *mdia, b"minf"), b"stbl")
        tables = [(kk, x, y) for kk, x, y in boxes(data, *stbl) if kk in (b"stsz", b"stz2")]
        if len(tables) != 1:
            raise LengthError("a video track without one sample size table")
        kind, x, y = tables[0]
        if y - x < 12:
            raise LengthError("a sample size table is cut short")
        size, n = struct.unpack(">II", data[x + 4:x + 12])
        # the table must hold an entry for every sample it counts (stsz: 4 bytes each unless all samples have one
        # size; stz2: 4, 8 or 16 bits each)
        if kind == b"stsz":
            need = 0 if size else 4 * n
        else:
            bits = size & 0xFF
            if bits not in (4, 8, 16):
                raise LengthError("a compact sample size table has an unexpected field size")
            need = (n * bits + 7) // 8
        if y - x - 12 < need:
            raise LengthError("a sample size table is shorter than its number of samples")
        counts.append(n)
    if len(counts) != 1:
        raise LengthError(f"expected one video track, found {len(counts)}")
    if counts[0] <= 0:
        raise LengthError("the video track has no frames")
    return counts[0]


def read_sheet(path):
    with open(path, newline="", encoding="utf-8") as f:
        rd = csv.DictReader(f)
        if rd.fieldnames != SHEET_COLS:
            raise LengthError("the score sheet's header is not " + ",".join(SHEET_COLS))
        rows = [dict(r) for r in rd]
    codes = [r.get("code") or "" for r in rows]
    if not rows or len(set(codes)) != len(codes) or not all(CODE_RE.match(c) for c in codes):
        raise LengthError("the score sheet has no rows, a repeated code or a code of an unexpected form")
    if [r.get("order") for r in rows] != [str(i) for i in range(1, len(rows) + 1)]:
        raise LengthError("the order column of the score sheet is not 1..N")
    return codes


def lengths(grade_dir):
    """[{code, wrist, exterior_1, exterior_2}] in the order of the blank score sheet. No error names a code."""
    codes = read_sheet(os.path.join(grade_dir, "score_sheet.csv"))
    out = []
    for c in codes:
        row = {"code": c}
        for cam in CAMERAS:
            path = os.path.join(grade_dir, c, cam + ".mp4")
            if not os.path.isfile(path):
                raise LengthError("a video is missing in a coded folder")
            try:
                row[cam] = frame_count(open(path, "rb").read())
            except LengthError as e:
                raise LengthError(f"a coded video cannot be read: {e}")
        out.append(row)
    return out


def write_lengths(path, rows):
    if os.path.exists(path):
        raise LengthError(f"{path} exists; not overwriting")
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=LENGTH_COLS)
        w.writeheader()
        w.writerows(rows)
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def cmd_lengths(args):
    rows = lengths(args.grade)
    sha = write_lengths(args.out, rows)
    print(f"coded folders {len(rows)}; file sha256 {sha}")


def box(kind, payload):
    return struct.pack(">I4s", 8 + len(payload), kind) + payload


def fake_mp4(frames, handler=b"vide", extra_track=None, fragmented=False, table=b"stsz", big=False, short=None):
    """A minimal MP4 file whose only video track has `frames` samples. For self-tests and rehearsals."""
    def trak(h, n):
        if table == b"stsz":
            stsz = box(table, struct.pack(">III", 0, 0, n) + b"\0\0\1\0" * (n if short is None else short))
        else:
            stsz = box(table, struct.pack(">III", 0, 16, n) + b"\1\0" * (n if short is None else short))
        stbl = box(b"stbl", box(b"stsd", b"\0" * 8) + stsz)
        hdlr = box(b"hdlr", struct.pack(">II4s", 0, 0, h) + b"\0" * 13)
        return box(b"trak", box(b"tkhd", b"\0" * 84) + box(b"mdia", box(b"mdhd", b"\0" * 24) + hdlr
                                                             + box(b"minf", stbl)))
    moov = box(b"mvhd", b"\0" * 100) + trak(handler, frames)
    if extra_track:
        moov += trak(*extra_track)
    if fragmented:
        moov += box(b"mvex", b"")
    mdat = b"\0" * 32
    mdat_box = (struct.pack(">I4sQ", 1, b"mdat", 16 + len(mdat)) + mdat) if big else box(b"mdat", mdat)
    return box(b"ftyp", b"isom\0\0\x02\0isomiso2mp41") + mdat_box + box(b"moov", moov)


def selftest(args=None):
    assert frame_count(fake_mp4(2700)) == 2700 and frame_count(fake_mp4(1)) == 1
    assert frame_count(fake_mp4(321, extra_track=(b"soun", 999))) == 321      # a sound track is not counted
    assert frame_count(fake_mp4(77, table=b"stz2")) == 77 and frame_count(fake_mp4(55, big=True)) == 55
    for bad in (fake_mp4(0), fake_mp4(5, handler=b"soun"), fake_mp4(5, extra_track=(b"vide", 6)),
                fake_mp4(5, fragmented=True), fake_mp4(5)[:-9], b"video", b"", fake_mp4(5) + b"\0\0\0",
                fake_mp4(5).replace(b"stsz", b"free"), fake_mp4(5).replace(b"moov", b"free"),
                fake_mp4(2700, short=2699), fake_mp4(9, table=b"stz2", short=8)):   # a count without its entries
        try:
            frame_count(bad)
            raise AssertionError("a bad file was accepted")
        except LengthError:
            pass
    with tempfile.TemporaryDirectory() as tmp:
        grade = os.path.join(tmp, "grade")
        os.makedirs(grade)
        codes = ["0a1b2c3d", "ffee0011", "12345678"]
        want = {}
        with open(os.path.join(grade, "score_sheet.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(SHEET_COLS)
            for i, c in enumerate(codes, start=1):
                w.writerow([i, c, "sponge-in-bowl", "", ""])
                os.makedirs(os.path.join(grade, c))
                want[c] = [100 * i + k for k in range(3)]
                for cam, n in zip(CAMERAS, want[c]):
                    open(os.path.join(grade, c, cam + ".mp4"), "wb").write(fake_mp4(n))
        rows = lengths(grade)
        assert [r["code"] for r in rows] == codes and all([r[c] for c in CAMERAS] == want[r["code"]] for r in rows)
        out = os.path.join(tmp, "lengths.csv")
        sha = write_lengths(out, rows)
        assert sha == hashlib.sha256(open(out, "rb").read()).hexdigest() and os.stat(out).st_mode & 0o077 == 0
        back = list(csv.DictReader(open(out, newline="")))
        assert [r["code"] for r in back] == codes and back[1]["wrist"] == "200" and list(back[0]) == LENGTH_COLS
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            cmd_lengths(argparse.Namespace(grade=grade, out=os.path.join(tmp, "again.csv")))
        text = buf.getvalue()
        assert text == f"coded folders 3; file sha256 {sha}\n" and not any(c in text for c in codes)

        def refused(fn):
            try:
                fn()
            except LengthError as e:
                assert not any(c in str(e) for c in codes), "an error names a code"
                return True
            return False
        assert refused(lambda: write_lengths(out, rows))                                 # not overwriting
        os.remove(os.path.join(grade, codes[1], "exterior_2.mp4"))
        assert refused(lambda: lengths(grade))                                           # a video is missing
        open(os.path.join(grade, codes[1], "exterior_2.mp4"), "wb").write(b"video")
        assert refused(lambda: lengths(grade))                                           # not an MP4 file
    try:  # with PyAV: the count of the sample table is the number of frames that decode
        import av
        from PIL import Image
    except ImportError:
        print("selftest ok (the check against decoded frames was skipped: PyAV or Pillow is not installed here)")
        return
    with tempfile.TemporaryDirectory() as tmp:
        for n in (1, 37, 300):
            path = os.path.join(tmp, f"v{n}.mp4")
            with av.open(path, "w", format="mp4") as out:
                st = out.add_stream("libx264", rate=30)
                st.codec_context.width, st.codec_context.height, st.codec_context.pix_fmt = 96, 64, "yuv420p"
                for i in range(n):
                    img = Image.new("RGB", (96, 64), (i * 7 % 256, i * 3 % 256, 60))
                    for pkt in st.encode(av.VideoFrame.from_image(img)):
                        out.mux(pkt)
                for pkt in st.encode():
                    out.mux(pkt)
            with av.open(path) as c:
                decoded = sum(1 for _ in c.decode(c.streams.video[0]))
            assert frame_count(open(path, "rb").read()) == decoded == n
    print("selftest ok (with the check against decoded frames)")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("lengths")
    p.add_argument("--grade", required=True)
    p.add_argument("--out", required=True)
    p.set_defaults(fn=cmd_lengths)
    sub.add_parser("selftest").set_defaults(fn=selftest)
    args = ap.parse_args()
    try:
        args.fn(args)
    except LengthError as e:
        sys.exit(f"error: {e}")


if __name__ == "__main__":
    main()
