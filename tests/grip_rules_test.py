"""CPU check of serving-v36c's two grip rules (MOLMOBOT_GRIP_FOLLOW, MOLMOBOT_PI05_OPEN_DEBOUNCE), run in the v36b image:
the new server package at /tmp/srv, the shipped one (serving-v35n's server.py, as in v36b) loaded beside it from
/opt/molmobot-serving. No GPU, no model.
1. Both switches off: `_safe` and `_infer_pi05` answer exactly as the shipped server (joints, grip, session state).
2. Follow on: the joint targets are still exactly the shipped ones and inside the cap; the grip is the planned one where
   the capped arm is on the plan, is put off only when the arm never gets there, and a put-off is counted only then.
3. Debounce on: open runs of at most n steps after a closed step stay closed, longer ones open, the session's grip
   state and its hold follow the answer.
4. Both on: no short open run is left after the follow step; the joint targets are unchanged.
5. A whole real session through `infer` with a plan that is over the cap in every chunk: the shipped server never
   closes the gripper, the new one closes it in the chunk, and both command the same joint targets."""
import importlib.util, logging, sys
logging.disable(logging.CRITICAL)  # thousands of safety lines otherwise
sys.path.insert(0, '/tmp/srv')
import numpy as np
from molmobot_serving import server as S

spec = importlib.util.spec_from_file_location('shipped_server', '/opt/molmobot-serving/molmobot_serving/server.py')
O = importlib.util.module_from_spec(spec); sys.modules['shipped_server'] = O; spec.loader.exec_module(O)
assert not hasattr(O, 'follow_grip') and hasattr(S, 'follow_grip'), 'old and new servers are not the expected ones'
assert not S.GRIP_FOLLOW and S.PI05_OPEN_DEBOUNCE == 0, 'run this test without the two switches in the environment'
for name in ('MAX_COMMAND_STEP', 'JOINT_LIMIT_MARGIN', 'STEP_CAP_SESSIONS', 'JOINT_CLIP_SESSIONS', 'PI05_HOLD_STEPS', 'PI05_ROUTE'):
    assert getattr(S, name) == getattr(O, name), name

HOME = S.REAL_HOME.copy()
rng = np.random.default_rng(1128)
IMG = np.zeros((360, 640, 3), np.uint8)


def session(M, cap=0.15, margin=0.02, routed=True):
    x = M.MolmoBotSession.__new__(M.MolmoBotSession)
    x._cap, x._margin, x._reference, x._safety, x._deferred = cap, margin, HOME.copy(), (0, 0), 0
    x._commanded, x._holds, x._closed, x._remote, x._routed, x._previous = HOME.copy(), [], False, None, routed, None
    return x


def chunk(steps, joint=0, start=None):
    t = np.repeat((HOME if start is None else start)[None], len(steps), 0); t[:, joint] += np.cumsum(steps); return t


def run(M, steps, grip, was_closed, cap=0.15, margin=0.02, holds=False, routed=True, targets=None):
    x = session(M, cap, margin, routed); t = chunk(steps) if targets is None else np.array(targets, float); g = np.array(grip, float)
    if holds:
        x._holds = [(t[-1].copy(), g[-1:].copy(), 8)]
    x._closed = bool(g[-1] > 0.5)  # what the planning step leaves
    out = x._safe({M.JOINT_POSITION: t.copy(), M.GRIP: g.copy()}, {M.STATE: np.append(HOME, 0.0), M.TASK: 'test'}, was_closed)
    return x, t, np.asarray(out[M.JOINT_POSITION], float), np.asarray(out[M.GRIP], float).reshape(-1)


def same_state(a, b):
    assert np.array_equal(a[2], b[2], equal_nan=True) and np.array_equal(a[3], b[3], equal_nan=True), 'answers differ'
    assert a[0]._closed == b[0]._closed and a[0]._deferred == b[0]._deferred and a[0]._safety == b[0]._safety
    assert np.array_equal(a[0]._reference, b[0]._reference) and np.array_equal(a[0]._commanded, b[0]._commanded)
    assert len(a[0]._holds) == len(b[0]._holds)
    for (t1, g1, n1), (t2, g2, n2) in zip(a[0]._holds, b[0]._holds):
        assert np.array_equal(t1, t2) and np.array_equal(np.asarray(g1, float), np.asarray(g2, float)) and n1 == n2


def random_case():
    n = 15
    steps = rng.normal(0, 0.06, n) * (rng.random(n) < 0.8) + (rng.random(n) < 0.15) * rng.choice([-1, 1], n) * rng.uniform(0.15, 0.5, n)
    t = np.repeat(HOME[None], n, 0) + np.cumsum(rng.normal(0, 0.01, (n, 7)), axis=0); t[:, 0] += np.cumsum(steps)
    if rng.random() < 0.05:
        t[rng.integers(n), rng.integers(7)] = np.nan
    g = np.zeros(n); k = int(rng.integers(1, 5)); cuts = np.sort(rng.integers(0, n, k)); v = float(rng.random() < 0.5)
    last = 0
    for c in list(cuts) + [n]:
        g[last:c] = v; v = 1.0 - v; last = c
    return t, g, bool(rng.random() < 0.5), bool(rng.random() < 0.5)


class Fake:
    """A pi0.5 that answers a fixed (steps, 8) chunk."""
    def __init__(self, actions): self.actions = np.array(actions, float)
    def connect(self, wait): return self, {}
    def observation(self, *a): return {}
    def infer(self, conn, o, timeout): return self.actions.copy()
    def close(self): pass


def pi05(M, grip, closed):
    x = session(M); x._closed = closed
    a = np.zeros((len(grip), 8)); a[:, :7] = HOME + 0.001 * np.arange(1, len(grip) + 1)[:, None]; a[:, 7] = grip
    x._pi05 = Fake(a)
    r = M.MolmoBotSession._infer_pi05(x, {M.TASK: 'test', M.EXTERIOR_IMAGE: IMG, M.WRIST_IMAGE: IMG}, HOME, np.append(HOME, 0.0))
    return x, np.asarray(r[M.GRIP], float)


def no_short_open(g, was_closed, n):
    return np.array_equal(S.debounce(g, was_closed, n)[0], g)


# 1. Switches off: exactly the shipped server.
put_off = 0
for _ in range(3000):
    t, g, wc, holds = random_case()
    a = run(S, None, g, wc, holds=holds, targets=t); b = run(O, None, g, wc, holds=holds, targets=t)
    same_state(a, b); put_off += b[0]._deferred
for _ in range(300):
    g = rng.random(15) * (rng.random(15) < 0.7) + 0.6 * (rng.random(15) < 0.5); wc = bool(rng.random() < 0.5)
    a = pi05(S, g, wc); b = pi05(O, g, wc)
    assert np.array_equal(a[1], b[1]) and a[0]._closed == b[0]._closed and np.array_equal(a[0]._holds[0][1], b[0]._holds[0][1])
print('1. switches off: 3000 random chunks through _safe (%d with a put-off) and 300 through _infer_pi05 equal the shipped server' % put_off)

# 2. Follow on.
S.GRIP_FOLLOW = True
# 2a. No cut step: the answer is returned untouched.
x = session(S); clean = {S.JOINT_POSITION: chunk([0.05] * 15), S.GRIP: np.array([0.0] * 5 + [1.0] * 10)}
assert x._safe(clean, {S.STATE: np.append(HOME, 0.0), S.TASK: 'test'}, False) is clean
# 2b. One cut at the chunk's first step; the arm is on the plan from the second step: shipped puts the close off, new closes as planned.
a = run(S, [0.20] + [0.05] * 14, [0] * 5 + [1] * 10, False); b = run(O, [0.20] + [0.05] * 14, [0] * 5 + [1] * 10, False)
assert np.array_equal(a[2], b[2]) and list(b[3]) == [0] * 15 and not b[0]._closed and b[0]._deferred == 1
assert list(a[3]) == [0] * 5 + [1] * 10 and a[0]._closed and a[0]._deferred == 0 and a[0]._followed == 1, (a[3], a[0]._deferred)
# 2c. The same for an open while closed, with a hold: the hold keeps the chunk's last grip and the capped end pose.
a = run(S, [0.20] + [0.05] * 14, [1] * 5 + [0] * 10, True, holds=True); b = run(O, [0.20] + [0.05] * 14, [1] * 5 + [0] * 10, True, holds=True)
assert list(b[3]) == [1] * 15 and b[0]._closed and list(a[3]) == [1] * 5 + [0] * 10 and not a[0]._closed
assert float(np.asarray(a[0]._holds[0][1]).reshape(-1)[0]) == 0.0 and np.array_equal(a[0]._holds[0][0], a[2][-1]) and a[0]._holds[0][2] == 8
# 2d. The close is planned while the arm lags; it closes at the step where the arm arrives.
steps = [0.02] * 3 + [0.30] * 4 + [0.0] * 8
a = run(S, steps, [0] * 5 + [1] * 10, False); b = run(O, steps, [0] * 5 + [1] * 10, False)
lag = np.abs(a[2] - a[1]).max(1); first_on = int(np.argmax((lag <= 0.02) & (np.arange(15) >= 3)))
assert np.array_equal(a[2], b[2]) and lag[5] > 0.02 and first_on > 5, (lag, first_on)
assert list(a[3]) == [0] * first_on + [1] * (15 - first_on) and a[0]._closed and a[0]._deferred == 0 and a[0]._followed == 1
# 2e. The arm never gets back on the plan: put off, as shipped, and counted as a put-off.
a = run(S, [0.30] * 15, [0] * 5 + [1] * 10, False); b = run(O, [0.30] * 15, [0] * 5 + [1] * 10, False)
same_state(a, b); assert list(a[3]) == [0] * 15 and a[0]._deferred == 1 and getattr(a[0], '_followed', 0) == 0
# 2f. A change before the first cut is kept, one planned during the lag waits for the arm.
steps = [0.05] * 4 + [0.40] + [0.0] * 10
a = run(S, steps, [0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], False)
lag = np.abs(a[2] - a[1]).max(1); back = int(np.argmax((lag <= 0.02) & (np.arange(15) >= 4)))
assert list(a[3]) == [0, 0] + [1] * (back - 2) + [0] * (15 - back), (a[3], back)
# 2g. Limit clip: a plan past the limit counts as on the plan at the clipped pose.
near = HOME.copy(); near[6] = S.FRANKA_Q_MAX[6] - 0.10
t = np.repeat(near[None], 15, 0); t[:, 6] += 0.03 * np.arange(1, 16); t[0, 0] += 0.2; t[1:, 0] += 0.2
xs = [session(M) for M in (S, O)]
outs = []
for M, x in zip((S, O), xs):
    x._reference = near.copy()
    outs.append(x._safe({M.JOINT_POSITION: t.copy(), M.GRIP: np.array([0.0] * 8 + [1.0] * 7)}, {M.STATE: np.append(near, 0.0), M.TASK: 'test'}, False))
assert np.array_equal(outs[0][S.JOINT_POSITION], outs[1][O.JOINT_POSITION]) and float(np.max(outs[0][S.JOINT_POSITION][:, 6])) <= S.FRANKA_Q_MAX[6] - 0.02 + 1e-9
assert list(outs[1][O.GRIP]) == [0] * 15 and list(outs[0][S.GRIP]) == [0] * 8 + [1] * 7, outs[0][S.GRIP]
# 2h. No cap (a simulated session): nothing changes.
a = run(S, [0.30] * 15, [0] * 5 + [1] * 10, False, cap=0.0, margin=-1); assert list(a[3]) == [0] * 5 + [1] * 10 and np.array_equal(a[2], a[1])
# 2i. Random chunks: joints exactly the shipped ones and inside the cap, the grip by an independent statement of the rule.
kept = later = off = 0
for _ in range(3000):
    t, g, wc, holds = random_case()
    a = run(S, None, g, wc, holds=holds, targets=t); b = run(O, None, g, wc, holds=holds, targets=t)
    assert np.array_equal(a[2], b[2]) and np.isfinite(a[2]).all()
    assert np.abs(np.diff(np.vstack([HOME[None], a[2]]), axis=0)).max() <= 0.15 + 1e-9
    assert a[0]._safety == b[0]._safety and np.array_equal(a[0]._reference, b[0]._reference)
    if b[0]._deferred == 0:
        same_state(a, b); continue
    plan = np.clip(t, S.FRANKA_Q_MIN + 0.02, S.FRANKA_Q_MAX - 0.02)
    want, cur = [], float(wc)
    for i in range(15):
        d = np.abs(a[2][i] - plan[i])
        if np.isfinite(d).all() and d.max() <= 0.02:
            cur = g[i]
        want.append(cur)
    assert list(a[3]) == want, (a[3], want)
    assert a[0]._closed == bool(want[-1] > 0.5)
    for _, hg, _ in a[0]._holds:
        assert (np.asarray(hg, float) == want[-1]).all()
    changed = any(v != float(wc) for v in want)
    assert a[0]._deferred == (0 if changed else 1) and getattr(a[0], '_followed', 0) == (1 if changed else 0)
    kept += changed and want == list(g); later += changed and want != list(g); off += not changed
print('2. follow on: joint targets equal the shipped ones in 3000 random chunks; of %d chunks the shipped rule put off, the grip '
      'is as planned in %d, later in the chunk in %d, still put off in %d' % (kept + later + off, kept, later, off))
assert kept > 100 and later > 100 and off > 20
S.GRIP_FOLLOW = False

# 3. Debounce on.
S.PI05_OPEN_DEBOUNCE = 2
hi, lo = 0.9, 0.1
x, g = pi05(S, [hi] * 5 + [lo] + [hi] * 9, True); assert list(g) == [1] * 15 and x._closed          # a 1-step blip inside
x, g = pi05(S, [hi] * 5 + [lo, lo] + [hi] * 8, True); assert list(g) == [1] * 15                    # a 2-step blip
x, g = pi05(S, [hi] * 5 + [lo] * 3 + [hi] * 7, True); assert list(g) == [1] * 5 + [0] * 3 + [1] * 7  # 3 steps: opens
x, g = pi05(S, [hi] * 13 + [lo] * 2, True)                                                          # 2 open steps at the end
assert list(g) == [1] * 15 and x._closed and float(np.asarray(x._holds[0][1]).reshape(-1)[0]) == 1.0 and x._holds[0][2] == S.PI05_HOLD_STEPS
x, g = pi05(S, [lo] * 2 + [hi] * 13, True); assert list(g) == [1] * 15                              # the chunk starts with the blip
x, g = pi05(S, [lo] * 15, True); assert list(g) == [0] * 15 and not x._closed                       # a release
x, g = pi05(S, [lo] * 2 + [hi] * 13, False); assert list(g) == [0] * 2 + [1] * 13                   # open before: a close, untouched
x, g = pi05(O, [hi] * 5 + [lo] + [hi] * 9, True); assert list(g) == [1] * 5 + [0] + [1] * 9         # the shipped server blips
for _ in range(2000):
    g = (rng.random(15) < rng.random()).astype(float); wc = bool(rng.random() < 0.5); n = int(rng.integers(1, 4))
    d, inner, tail = S.debounce(g, wc, n)
    assert np.array_equal(S.debounce(d, wc, n)[0], d) and (d >= g).all() and tail <= 1
    assert np.array_equal(S.debounce(g, wc, 0)[0], g)
print('3. debounce: runs of 1 and 2 open steps stay closed inside a chunk, at its start and at its end; 3 steps and a release open; '
      'twice equals once on 2000 random grips')

# 4. Both on.
S.GRIP_FOLLOW = True
# The arm is on the plan at step 5 only among the open steps 5-8 of the plan (one fast step at 6, slow recovery): following
# alone would leave a short open run; with the debounce it stays closed, and a long enough run still opens.
left = fixed = 0
for _ in range(4000):
    t, g, wc, holds = random_case()
    S.PI05_OPEN_DEBOUNCE = 0; a0 = run(S, None, g, wc, holds=holds, targets=t)
    S.PI05_OPEN_DEBOUNCE = 2
    g2 = S.debounce(g, wc, 2)[0]  # what `_infer_pi05` hands to `_safe`
    a = run(S, None, g2, wc, holds=holds, targets=t); b = run(O, None, g2, wc, holds=holds, targets=t)
    assert np.array_equal(a[2], b[2]) and np.array_equal(a[2], a0[2])
    assert no_short_open(a[3], wc, 2), (g2, a[3])
    assert a[0]._closed == bool(a[3][-1] > 0.5)
    S.PI05_OPEN_DEBOUNCE = 0; plain = run(S, None, g2, wc, holds=holds, targets=t); S.PI05_OPEN_DEBOUNCE = 2
    short = not no_short_open(plain[3], wc, 2); left += short; fixed += short and no_short_open(a[3], wc, 2)
    # a MolmoBot session (not routed) is not debounced
    m = run(S, None, g2, wc, holds=holds, targets=t, routed=False); assert np.array_equal(m[3], plain[3])
assert left > 0 and fixed == left, (left, fixed)
print('4. both on: in 4000 random chunks the follow step alone left a short open run %d times, none with the debounce after it; '
      'joint targets unchanged' % left)
S.GRIP_FOLLOW = False; S.PI05_OPEN_DEBOUNCE = 0


# 5. A real session through `infer`: a plan that is over the cap in every chunk.
class Planner:
    """From the observed pose: two fast steps to a grasp pose 0.4 rad on, rest there and close at step 6, then lift
    with 0.3 rad steps on joint 1 (the fast lift is cut too)."""
    def __init__(self): self.calls = 0
    def connect(self, wait): return self, {}
    def observation(self, joints, grip, exterior, wrist, task): self.joints = np.asarray(joints, float); return {}
    def infer(self, conn, o, timeout):
        self.calls += 1
        a = np.zeros((15, 8)); q = self.joints.copy()
        for i in range(15):
            if i < 2: q[0] += 0.2
            elif i >= 12: q[1] += 0.3 * (1 if self.calls % 2 else -1)
            a[i, :7] = q; a[i, 7] = 0.9 if i >= 6 else 0.1
        return a
    def close(self): pass


def full_session(M, p):
    s = M.MolmoBotSession.__new__(M.MolmoBotSession); s._pick = None
    s._agent = type('A', (), {'n_obs_steps': 2})(); s._batcher = type('B', (), {'has_expert': lambda self, n: False})(); s._side_weights = None
    s._exterior = M.EXTERIOR_IMAGE; s._previous = None; s._previous_joints = None; s._expert = None
    s._continuous = False; s._holds = []; s._closed = False; s._latch = False; s._pick_only = False
    s._commanded = None; s._carry = False; s._grasp_at = None; s._grasp_peak = 0.0
    s._pi05 = p; s._remote = None; s._routed = False
    return s


def episode(M, calls=12):
    p = Planner(); s = full_session(M, p)
    q, g, path, grips = HOME.copy(), 3 / 255, [HOME.copy()], []
    for _ in range(calls):
        o = {M.TASK: 'put the marker in the mug', M.STATE: np.append(q, g), M.EXTERIOR_IMAGE: IMG, M.EXTERIOR_IMAGE_2: IMG, M.WRIST_IMAGE: IMG}
        r = s.infer(o)
        t = np.asarray(r[M.JOINT_POSITION], float); gr = np.asarray(r[M.GRIP], float).reshape(-1)
        path.extend(t); grips.extend(gr); q = t[-1].copy(); g = 3 / 255 if gr[-1] < 0.5 else 0.6
    return s, np.array(path), np.array(grips), p


so, po, go, _ = episode(O)
assert so._routed and so._cap == 0.15 and so._margin == 0.02, 'the test session is not a real pi0.5 session'
S.GRIP_FOLLOW = True; S.PI05_OPEN_DEBOUNCE = 2
sn, pn, gn, pl = episode(S)
S.GRIP_FOLLOW = False; S.PI05_OPEN_DEBOUNCE = 0
step = float(np.abs(np.diff(pn, axis=0)).max())
assert np.array_equal(po, pn) and step <= 0.15 + 1e-9 and (pn >= S.FRANKA_Q_MIN).all() and (pn <= S.FRANKA_Q_MAX).all()
assert go.max() == 0.0 and so._deferred == pl.calls, (go.max(), so._deferred)
first_close = int(np.argmax(gn > 0.5))
assert gn.max() == 1.0 and first_close < 15 and sn._deferred == 0 and sn._followed >= 1, (first_close, sn._deferred)
print('5. real session, %d plans over the cap in every chunk: shipped never closes (%d put-offs), v36c closes at step %d of the '
      'first chunk (%d put-offs, %d followed); same joint targets, largest step %.3f rad' % (pl.calls, so._deferred, first_close + 1, sn._deferred, sn._followed, step))
print('PASS (serving-v36c grip rules)')
