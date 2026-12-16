"""CPU check of serving-v35i's gripper-first routing in the image as built (ENV MOLMOBOT_GRIP_ROUTE=1 and
MOLMOBOT_PI05_ROUTE=robolab,real).
1. Every recorded start (starts.json: the real-robot check episodes, local MolmoSpaces and RoboLab episodes) takes the
   same route and gets the same step cap and limit margin with the gripper rule on as with it off (off = v35h).
2. What the rule is for: MolmoSpaces' reading stays on MolmoBot and off the real-session safety from ROBOLAB_HOME,
   REAL_HOME and poses near them (with the rule off they go to pi0.5); the real Robotiq's reading is a real session
   (pi0.5, step cap, limit clip) from any pose (off: MolmoBot without cap or clip from an unknown pose); RoboLab's
   reading goes to pi0.5 from any pose.
3. A reading that is none of the three is routed by the pose rules, exactly as with the rule off.
Usage: grip_route_test.py <starts.json>  (the image's server package at /tmp/srv, as the other probes)"""
import collections, json, sys
sys.path.insert(0, '/tmp/srv')
import numpy as np
from molmobot_serving import server as S

assert S.GRIP_ROUTE, 'the image does not set MOLMOBOT_GRIP_ROUTE=1'
assert S.PI05_ROUTE == ('robolab', 'real'), S.PI05_ROUTE
assert S.STEP_CAP_SESSIONS == 'real' and S.JOINT_CLIP_SESSIONS == 'real', (S.STEP_CAP_SESSIONS, S.JOINT_CLIP_SESSIONS)


class Fake:
    def __init__(self): self.calls = 0
    def connect(self, t): return object(), {}
    def observation(self, joints, grip, exterior, wrist, task):
        self.joints = np.asarray(joints, np.float64); return {}
    def infer(self, conn, obs, timeout):
        self.calls += 1
        a = np.zeros((15, 8)); a[:, :7] = self.joints + 0.001 * np.arange(1, 16)[:, None]
        return a


class NoBatcher:
    calls = 0
    def has_expert(self, n): return False
    def action_chunk(self, *a, **k): NoBatcher.calls += 1; raise RuntimeError('MolmoBot called')


def session(pi05):
    s = S.MolmoBotSession.__new__(S.MolmoBotSession); s._pick = None
    s._agent = type('A', (), {'n_obs_steps': 2})(); s._batcher = NoBatcher(); s._side_weights = None
    s._exterior = S.EXTERIOR_IMAGE; s._previous = None; s._previous_joints = None; s._expert = None
    s._continuous = False; s._holds = []; s._closed = False; s._latch = False; s._pick_only = False
    s._commanded = None; s._carry = False; s._grasp_at = None; s._grasp_peak = 0.0
    s._pi05 = pi05; s._remote = None; s._routed = False
    return s


IMAGE = np.zeros((360, 640, 3), np.uint8)


def route(q, g, rule=True):
    """(policy, step cap, limit margin) of an episode that starts at joints q with gripper reading g."""
    S.GRIP_ROUTE = rule
    try:
        f = Fake(); s = session(f)
        o = {S.TASK: 'put the block in the bowl', S.STATE: np.concatenate([q, [g]]).astype(np.float64), S.EXTERIOR_IMAGE: IMAGE,
             S.EXTERIOR_IMAGE_2: IMAGE, S.WRIST_IMAGE: IMAGE}
        before = NoBatcher.calls
        try:
            s.infer(o)
        except RuntimeError as e:
            assert str(e) == 'MolmoBot called', e
        except ValueError as e:
            # serving-v35l: a session with the limit clip refuses a start outside the Franka's hard limits.
            assert 'outside the joint limits' in str(e) and f.calls == 0 and NoBatcher.calls == before, e
            return 'refused'
        molmo = NoBatcher.calls - before
        assert (f.calls, molmo) in ((1, 0), (0, 1)), (f.calls, molmo)
        assert s._routed == (f.calls == 1), (s._routed, f.calls)
        return ('pi0.5' if f.calls else 'MolmoBot', round(float(s._cap), 6), round(float(s._margin), 6))
    finally:
        S.GRIP_ROUTE = True


REAL = ('pi0.5', 0.15, 0.02)       # a real session: pi0.5 with the step cap and the limit clip
PI05 = ('pi0.5', 0.0, -1.0)        # a RoboLab session: pi0.5 as v35d..v35h, no cap, no clip
MOLMO = ('MolmoBot', 0.0, -1.0)    # a MolmoSpaces session
expect = {'real': REAL, 'molmospaces': MOLMO, 'robolab': PI05}


def real(q):
    """What a real session that starts at q gets: REAL inside the hard limits, refused outside (serving-v35l)."""
    q = np.asarray(q, np.float64)
    return REAL if ((q >= S.FRANKA_Q_MIN) & (q <= S.FRANKA_Q_MAX)).all() else 'refused'

# 1. Recorded starts: the rule changes nothing.
starts = json.load(open(sys.argv[1]))
count = collections.Counter(); grips = collections.defaultdict(set)
for st in starts:
    q, g = np.asarray(st['q'], np.float64), float(st['grip'])
    on, off = route(q, g, True), route(q, g, False)
    assert on == off == expect[st['kind']], (st['kind'], g, on, off)
    assert S.environment_of(g) == st['kind'], (st['kind'], g, S.environment_of(g))
    count[st['kind']] += 1; grips[st['kind']].add(round(g, 6))
assert count['real'] == 35 and count['molmospaces'] >= 2000 and count['robolab'] >= 500, dict(count)

# 2. What the rule is for.
MS, RL, RB = S.MOLMOSPACES_GRIP, 0.0, 3 / 255
zeros = np.zeros(7)
far = np.array([0.6, 0.3, -0.5, -2.2, 0.4, 2.4, -0.7])  # 0.5 rad or more from both homes
assert np.abs(far - S.REAL_HOME).max() > 0.5 and np.abs(far - S.ROBOLAB_HOME).max() > 0.3
changed = 0
for q in (S.ROBOLAB_HOME, S.ROBOLAB_HOME + 0.05, S.ROBOLAB_HOME - 0.09, S.REAL_HOME, S.REAL_HOME + 0.1, S.REAL_HOME - 0.24):
    assert route(q, MS) == MOLMO, ('MolmoSpaces reading', q, route(q, MS))
    assert route(q, np.float32(0.0036)) == MOLMO, ('the warm-up and load-test reading', q)
    assert route(q, MS, False)[0] == 'pi0.5', ('rule off', q, route(q, MS, False)); changed += 1
mid = np.array([0.0, -0.5, 0.0, -1.5, 0.0, 1.5, 0.0])
real_poses = (zeros, mid, far, S.ROBOLAB_HOME, S.ROBOLAB_HOME + 0.05, S.REAL_HOME, S.REAL_HOME + 0.4, S.REAL_HOME - 0.3)
assert real(zeros) == 'refused' and sum(real(q) == REAL for q in real_poses) >= 4, [real(q) for q in real_poses]
for q in real_poses:
    for g in (RB, 2 / 255, 4 / 255, 12 / 255):
        assert route(q, g) == real(q), ('real reading', q, g, route(q, g))
assert route(far, RB, False) == MOLMO and route(zeros, RB, False) == MOLMO, 'rule off: a real arm away from REAL_HOME goes to MolmoBot'
assert route(S.ROBOLAB_HOME, RB, False) == PI05, 'rule off: a real arm at ROBOLAB_HOME gets pi0.5 without the cap'
for q in (zeros, far, S.ROBOLAB_HOME, S.ROBOLAB_HOME + 0.3):
    assert route(q, RL) == PI05 == route(q, RL, False), ('RoboLab reading', q, route(q, RL))
assert real(S.REAL_HOME) == REAL and route(S.REAL_HOME, RL) == REAL == route(S.REAL_HOME, RL, False), 'a zero reading at REAL_HOME stays a real session'

# 3. Other readings: the pose rules, as with the rule off.
# serving-v35n: -0.01 was in this list; a first reading outside [0, 1] now decides nothing (safety_fix_test, case 6).
others = (0.002, 0.0025, 0.0033, 1 / 255, 0.0045, 0.0055, 13 / 255, 0.06, 0.3, 0.8, 1.0)
for g in others:
    assert S.environment_of(g) is None, (g, S.environment_of(g))
    for q, want in ((zeros, MOLMO), (far, MOLMO), (S.ROBOLAB_HOME, PI05), (S.ROBOLAB_HOME + 0.05, PI05), (S.REAL_HOME, REAL), (S.REAL_HOME + 0.2, REAL)):
        want = real(q) if want == REAL else want
        assert route(q, g) == route(q, g, False) == want, (g, q, route(q, g), route(q, g, False), want)
for g, env in ((0.0, 'robolab'), (0.0017, 'robolab'), (MS, 'molmospaces'), (MS + 0.00019, 'molmospaces'), (MS - 0.00019, 'molmospaces'),
               (2 / 255, 'real'), (RB, 'real'), (0.0499, 'real'), (float('nan'), None)):
    assert S.environment_of(g) == env, (g, S.environment_of(g), env)
S.GRIP_ROUTE = False
assert all(S.environment_of(g) is None for g in (0.0, MS, RB)), 'the rule off reads no environment'
S.GRIP_ROUTE = True
print('grip_route_test ok: %d recorded starts keep their route (real %d, MolmoSpaces %d, RoboLab %d; readings %s); '
      '%d MolmoSpaces-reading starts at the homes stay on MolmoBot; real readings are real sessions from any pose; %d other readings follow the pose rules'
      % (len(starts), count['real'], count['molmospaces'], count['robolab'], {k: sorted(v)[:3] for k, v in grips.items()}, changed, len(others)))
