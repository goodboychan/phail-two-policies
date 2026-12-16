"""The grip rules of the server under test (/tmp/srv) against the ones the comparison runs used: `follow_grip` and
`debounce` are taken as source text from the test launcher (rl_ab_launch.py of rlproxy-sf, which made rl-capf-v36b
62/240, and whose debounce is the one of rl-new-v36b-db) and run on the same random inputs. CPU only, no model.
usage: follow_equiv_test.py <rl_ab_launch.py>"""
import ast, logging, sys
logging.disable(logging.CRITICAL)
sys.path.insert(0, '/tmp/srv')
import numpy as np
from molmobot_serving import server as S

src = open(sys.argv[1]).read()
ns = {'np': np, 's': S}
found = []
for node in ast.parse(src).body:
    if isinstance(node, ast.FunctionDef) and node.name in ('follow_grip', 'debounce'):
        exec(compile(ast.Module([node], []), sys.argv[1], 'exec'), ns)
        found.append(node.name)
assert sorted(found) == ['debounce', 'follow_grip'], found
rng = np.random.default_rng(1129)
HOME = S.REAL_HOME.copy()
n_follow = diff_rows = 0
for case in range(6000):
    n = int(rng.choice([8, 15]))
    planned = HOME[None] + np.cumsum(rng.normal(0, 0.08, (n, 7)), axis=0)
    if case % 37 == 0:
        planned[rng.integers(n), rng.integers(7)] = np.nan
    margin = float(rng.choice([0.02, 0.0, -1.0]))
    clipped = np.clip(planned, S.FRANKA_Q_MIN + margin, S.FRANKA_Q_MAX - margin) if margin >= 0 else planned
    off = rng.random(n) < 0.5
    safe = np.where(off[:, None], clipped + rng.normal(0, 0.05, (n, 7)), clipped + rng.uniform(-0.019, 0.019, (n, 7)))
    grip = (rng.random(n) < rng.random()).astype(np.float64)
    was = bool(rng.random() < 0.5)
    a = ns['follow_grip'](planned, safe, grip, was, margin, 0.02)
    b = S.follow_grip(planned, safe, grip, was, margin, 0.02)
    assert np.array_equal(a, b), ('follow_grip differs', case)
    n_follow += 1; diff_rows += int((b != grip).sum())
n_deb = changed = 0
for case in range(6000):
    n = int(rng.choice([8, 15])); grip = (rng.random(n) < rng.random()).astype(np.float64)
    was = bool(rng.random() < 0.5); k = int(rng.choice([1, 2, 3]))
    a, b = ns['debounce'](grip, was, k), S.debounce(grip, was, k)
    assert np.array_equal(np.asarray(a[0], float), np.asarray(b[0], float)) and int(a[1]) == int(b[1]) and int(a[2]) == int(b[2]), ('debounce differs', case)
    n_deb += 1; changed += int((np.asarray(b[0]) != grip).sum())
print('follow_grip equals the comparison run\'s in %d random chunks (%d steps kept back); debounce equals it in %d (%d steps changed)' % (n_follow, diff_rows, n_deb, changed))
print('PASS (follow_equiv_test)')
