"""CPU check of serving-v35j's and serving-v35k's fixes, against the server package at /tmp/srv. With argument `old` it states the
defects instead (run on v35i's server.py: the test must be able to fail).
1. A chunk with NaN targets: no NaN is returned, the step cap's reference stays finite, and the next chunk's steps
   stay within the cap (v35i: NaN returned, then a 0.60 rad step against the 0.15 rad cap).
2. A pi0.5 subprocess that is slow to accept and never answers: the call returns the hold within PI05_TIMEOUT_SEC + 1 s
   (v35i: connection and answer each waited PI05_TIMEOUT_SEC), also when the connection's close takes 6 s (v35j waited).
3. (v35k) A first observation whose joints are not finite: the call fails, no model runs, the session is not set up, no
   command is made (v35j: the model's first target stood in for the pose, 3.85 rad commanded). Later ones hold the
   last answered target. Every returned target in this test is finite and inside the Franka limits."""
import sys, time
sys.path.insert(0, '/tmp/srv')
import numpy as np
from molmobot_serving import server as S

old = sys.argv[1:] == ['old']
home = np.array([0.0, -0.6, 0.0, -2.2, 0.0, 1.6, 0.8])


def session():
    s = S.MolmoBotSession.__new__(S.MolmoBotSession)
    s._cap, s._margin, s._reference, s._safety, s._deferred = 0.15, 0.05, None, (0, 0), 0
    s._commanded, s._holds, s._closed, s._remote = None, [], False, None
    s._routed, s._previous = False, None
    return s


def inside(t):
    t = np.asarray(t, dtype=np.float64)
    return bool(np.isfinite(t).all() and (t >= S.FRANKA_Q_MIN).all() and (t <= S.FRANKA_Q_MAX).all())


def chunk(start, end, n=15):
    return start + (end - start) * (np.arange(1, n + 1) / n)[:, None]


# 1. NaN in a chunk, then a far chunk.
s = session()
obs = {S.STATE: np.append(home, 0.0), S.TASK: 'test'}
c1 = chunk(home, home + 0.05); c1[7:, 2] = np.nan
r1 = s._safe({S.JOINT_POSITION: c1, S.GRIP: np.zeros(15)}, obs)
c2 = np.repeat((home + 0.6)[None], 15, 0)
r2 = s._safe({S.JOINT_POSITION: c2, S.GRIP: np.zeros(15)}, obs)
t1, t2 = np.asarray(r1[S.JOINT_POSITION]), np.asarray(r2[S.JOINT_POSITION])
nan_out = int(np.isnan(t1).sum() + np.isnan(t2).sum())
seq = np.vstack([home[None], t1, t2])
step = float(np.nanmax(np.abs(np.diff(seq, axis=0)))) if not np.isnan(seq).all() else float('nan')
first2 = float(np.abs(t2[0] - t1[-1])[np.isfinite(t1[-1])].max())
jump2 = float(np.nanmax(np.abs(t2[0] - home)))
print('1. NaN values returned %d, largest step %.3f rad, first target of chunk 2 is %.3f rad from home, reference finite %s'
      % (nan_out, step, jump2, bool(np.isfinite(s._reference).all())))
if old:
    assert nan_out > 0 and jump2 > 0.5, 'the defect did not show on the old server'
else:
    assert nan_out == 0 and step <= 0.15 + 1e-9 and np.isfinite(s._reference).all(), (nan_out, step)
    assert inside(t1) and inside(t2)
    # a clean chunk is returned untouched (same object)
    s3 = session(); clean = {S.JOINT_POSITION: chunk(home, home + 0.05), S.GRIP: np.zeros(15)}
    assert s3._safe(clean, obs) is clean
    # plain cap as before
    out, limited, capped, largest = S.safe_targets(np.repeat((home + 0.6)[None], 3, 0), home, 0.15, -1)
    assert capped == 3 and abs(np.abs(out[0] - home).max() - 0.15) < 1e-9, (capped, out[0])


# 2. Slow connection, no answer.
class Slow:
    def connect(self, wait):
        time.sleep(min(wait, self.accept)); return self, {}
    def observation(self, *a): return {}
    def infer(self, conn, o, timeout):
        self.given = timeout; time.sleep(timeout); raise TimeoutError('no answer')
    def close(self):
        time.sleep(6.0); self.closed = True


S.PI05_TIMEOUT_SEC = 3.0
p = Slow(); p.accept = 2.0
s = session(); s._pi05 = p
img = np.zeros((4, 4, 3), np.uint8)
t = time.monotonic()
r = S.MolmoBotSession._infer_pi05(s, {S.TASK: 'test', S.EXTERIOR_IMAGE: img, S.WRIST_IMAGE: img}, home, np.append(home, 0.0))
took = time.monotonic() - t
hold = bool(np.allclose(np.asarray(r[S.JOINT_POSITION]), home))
print('2. slow subprocess: answered after %.1f s of a %.0f s limit, answer wait given %.1f s, holds the pose %s'
      % (took, S.PI05_TIMEOUT_SEC, p.given, hold))
if old:
    assert took > S.PI05_TIMEOUT_SEC + 1.5, 'the defect did not show on the old server'
else:
    assert took <= S.PI05_TIMEOUT_SEC + 0.5 and hold and s._remote is None, took
    assert not getattr(p, 'closed', False), 'the close was waited for'
    time.sleep(6.5); assert p.closed, 'the connection was never closed'
    # a chunk with NaN from pi0.5 holds too
    class Nan(Slow):
        def connect(self, wait): return self, {}
        def infer(self, conn, o, timeout):
            a = np.zeros((15, 8)); a[3, 1] = np.nan; return a
    s = session(); s._pi05 = Nan()
    r = S.MolmoBotSession._infer_pi05(s, {S.TASK: 'test', S.EXTERIOR_IMAGE: img, S.WRIST_IMAGE: img}, home, np.append(home, 0.0))
    assert np.allclose(np.asarray(r[S.JOINT_POSITION]), home)
if not old:
    # 3. Joints that are not finite.
    class Model:
        calls = 0
    def no_model(self, observation):
        Model.calls += 1
        return {S.JOINT_POSITION: np.repeat(np.full(7, 4.0)[None], 15, 0), S.GRIP: np.zeros(15)}
    S.MolmoBotSession._infer = no_model
    first = np.append(home, 0.0); first[1] = np.nan
    s = session()
    try:
        r = s.infer({S.STATE: first, S.TASK: 'test'}); raised = False
    except ValueError as e:
        raised = True; why = str(e)
    assert raised and Model.calls == 0 and s._reference is None and s._previous is None, (raised, Model.calls)
    print('3. first joints not finite: the call fails (%s), model calls %d' % (why[:60], Model.calls))
    # the reviewer's case on _safe itself: never plans from a pose that is not finite
    try:
        s._safe({S.JOINT_POSITION: np.repeat(np.full(7, 4.0)[None], 15, 0), S.GRIP: np.zeros(15)}, {S.STATE: first, S.TASK: 'test'}); raised = False
    except ValueError:
        raised = True
    assert raised
    # a measured start, a far plan (cut and clipped), then joints that are not finite: holds the last target
    s = session()
    r1 = s.infer({S.STATE: np.append(home, 0.0), S.TASK: 'test'})
    a = np.asarray(r1[S.JOINT_POSITION]); assert inside(a) and Model.calls == 1
    r2 = s.infer({S.STATE: first, S.TASK: 'test'})
    b = np.asarray(r2[S.JOINT_POSITION])
    assert Model.calls == 1 and inside(b) and np.allclose(b, a[-1]) and np.allclose(np.asarray(r2[S.GRIP]), 0.0), b[0]
    seq = np.vstack([home[None], a, b]); step = float(np.abs(np.diff(seq, axis=0)).max())
    assert step <= 0.15 + 1e-9, step
    print('   later joints not finite: holds the last target, largest step %.3f rad, all targets inside the limits' % step)
if not old and hasattr(S.MolmoBotSession, '_pi05_chunk'):
    # 4. (v35l) A connected subprocess whose send takes 2.5 s and whose answer never comes: still the one deadline.
    class SlowSend(Slow):
        def infer(self, conn, o, timeout):
            time.sleep(2.5); time.sleep(timeout); raise TimeoutError('no answer')
    p = SlowSend(); s = session(); s._pi05 = p; s._remote = p
    t = time.monotonic()
    r = S.MolmoBotSession._infer_pi05(s, {S.TASK: 'test', S.EXTERIOR_IMAGE: img, S.WRIST_IMAGE: img}, home, np.append(home, 0.0))
    took = time.monotonic() - t
    assert took <= S.PI05_TIMEOUT_SEC + 0.5 and s._remote is None and np.allclose(np.asarray(r[S.JOINT_POSITION]), home), took
    print('4. slow send: answered after %.1f s of a %.0f s limit' % (took, S.PI05_TIMEOUT_SEC))
    # a good answer is used and the connection kept
    class Good(Slow):
        def connect(self, wait): return self, {}
        def infer(self, conn, o, timeout):
            a = np.zeros((15, 8)); a[:, :7] = home + 0.01; return a
    g = Good(); s = session(); s._pi05 = g
    r = S.MolmoBotSession._infer_pi05(s, {S.TASK: 'test', S.EXTERIOR_IMAGE: img, S.WRIST_IMAGE: img}, home, np.append(home, 0.0))
    assert s._remote is g and np.allclose(np.asarray(r[S.JOINT_POSITION]), home + 0.01)
    # 5. (v35l) A real session's joints outside the hard limits are not a measured pose.
    assert S.GRIP_ROUTE, 'the image does not set MOLMOBOT_GRIP_ROUTE=1'
    Model.calls = 0
    out = np.append(home, 3 / 255); out[0] = 3.10
    s = session()
    try:
        s.infer({S.STATE: out, S.TASK: 'test'}); raised = False
    except ValueError as e:
        raised = True; why = str(e)
    assert raised and Model.calls == 0, (raised, Model.calls)
    # the reviewer's case: the pi0.5 hold from 3.10 rad never reaches the arm, and _safe refuses it too
    s = session(); s._pi05 = Slow(); s._pi05.accept = 0.0
    try:
        s._safe({S.JOINT_POSITION: np.repeat(out[None, :7], 8, 0), S.GRIP: np.zeros(8)}, {S.STATE: out, S.TASK: 'test'}); raised = False
    except ValueError:
        raised = True
    assert raised, 'a command past the joint limit was returned'
    # later in a real session: holds the last target
    s = session(); s._previous = [np.zeros(1)]
    r1 = s._safe({S.JOINT_POSITION: chunk(home, home + 0.05), S.GRIP: np.zeros(15)}, {S.STATE: np.append(home, 3 / 255), S.TASK: 'test'})
    s._reference = np.asarray(r1[S.JOINT_POSITION])[-1].copy()
    r2 = s.infer({S.STATE: out, S.TASK: 'test'})
    assert Model.calls == 0 and inside(r2[S.JOINT_POSITION]) and np.allclose(np.asarray(r2[S.JOINT_POSITION]), s._reference)
    # a MolmoSpaces session (no clip) outside the limits is planned as before
    s = session(); s._margin, s._cap = -1.0, 0.0
    ms = np.append(home, S.MOLMOSPACES_GRIP); ms[0] = 3.10
    s.infer({S.STATE: ms, S.TASK: 'test'})
    assert Model.calls == 1
    print('5. real joints outside the limits: first call fails (%s), later ones hold; MolmoSpaces sessions unchanged' % why[:48])
def nothing(r):
    return np.asarray(r[S.JOINT_POSITION]).shape == (0, 7) and np.asarray(r[S.GRIP]).shape == (0,)


if not old and 'serving-v35n' in open(S.__file__).read():
    # 6. (v35m) A first observation without a finite gripper reading decides nothing.
    Model.calls = 0
    edge = home.copy(); edge[0] = 2.80
    def far_model(self, observation):
        Model.calls += 1
        # what _infer does at a first observation, as far as the safety goes
        st = np.asarray(observation[S.STATE], np.float64)
        if self._previous is None:
            env = S.environment_of(float(st[7]))
            real = env == 'real' or (env != 'molmospaces' and S.real_start(st[:7]))
            self._cap, self._margin = S.step_cap_for(real), S.joint_margin_for(real)
            self._previous = [np.zeros(1)]
        t = np.repeat(st[None, :7], 15, 0).copy(); t[:, 0] = 3.00
        return {S.JOINT_POSITION: t, S.GRIP: np.zeros(15)}
    S.MolmoBotSession._infer = far_model
    def fresh():
        s = session(); s._cap, s._margin = S.step_cap_for(False), S.joint_margin_for(False); return s
    s = fresh()
    r = s.infer({S.STATE: np.append(edge, 3 / 255), S.TASK: 'test'})
    normal = float(np.asarray(r[S.JOINT_POSITION]).max())
    s = fresh()
    r0 = s.infer({S.STATE: np.append(edge, np.nan), S.TASK: 'test'})
    assert Model.calls == 1 and s._previous is None and nothing(r0), 'decided on a NaN gripper'
    r1 = s.infer({S.STATE: edge, S.TASK: 'test'})  # no gripper channel at all
    assert Model.calls == 1 and s._previous is None and nothing(r1)
    for bad in (-0.01, 1.1, np.inf):  # v35n: a first reading outside [0, 1] decides nothing either
        rb = s.infer({S.STATE: np.append(edge, bad), S.TASK: 'test'})
        assert Model.calls == 1 and s._previous is None and nothing(rb), bad
    assert s._reference is None and s._commanded is None and not s._closed
    # the deployed client's own decoder makes no command of the empty chunk
    try:
        from positronic.policy.codecs.action import SplitActionChunk
        assert SplitActionChunk().decode(r0) == []
        decoded = 'positronic decodes it to no commands'
    except ImportError:
        decoded = 'positronic is not in the image: decoder not checked here'
    r2 = s.infer({S.STATE: np.append(edge, 3 / 255), S.TASK: 'test'})
    after = float(np.asarray(r2[S.JOINT_POSITION]).max())
    assert Model.calls == 2 and s._margin >= 0 and inside(r2[S.JOINT_POSITION]) and abs(after - normal) < 1e-9, (after, normal)
    r3 = s.infer({S.STATE: np.append(edge, np.nan), S.TASK: 'test'})  # later: holds the last target
    assert Model.calls == 2 and np.allclose(np.asarray(r3[S.JOINT_POSITION]), np.asarray(r2[S.JOINT_POSITION])[-1])
    out = edge.copy(); out[0] = 3.10
    s = fresh()
    assert nothing(s.infer({S.STATE: np.append(out, np.nan), S.TASK: 'test'})) and Model.calls == 2
    print('6. first gripper NaN, missing or outside [0, 1]: empty chunk (%s), nothing decided; with the reading back the '
          'largest target is %.4f rad (%.4f with a normal first reading, hard limit %.4f)' % (decoded, after, normal, S.FRANKA_Q_MAX[0]))
print('PASS (%s)' % ('defects shown on the old server' if old else 'v35j to v35n fixes'))
