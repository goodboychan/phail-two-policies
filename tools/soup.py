"""Proposal A: weight interpolation of two pi0.5 DROID joint-position checkpoints (CPU only, numpy).
out = (1 - alpha) * A + alpha * B.  Usage: soup.py <A dir> <B dir> <alpha> [out dir]
Without an out dir it only compares the two parameter trees."""
import pathlib, shutil, sys
import numpy as np
import orbax.checkpoint as ocp
from openpi.models import model as _model

a_dir, b_dir, alpha = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]), float(sys.argv[3])
out = pathlib.Path(sys.argv[4]) if len(sys.argv) > 4 else None

def flat(tree, pre=()):
    if isinstance(tree, dict):
        for k in sorted(tree):
            yield from flat(tree[k], pre + (k,))
    else:
        yield pre, tree

A = _model.restore_params(a_dir / 'params', restore_type=np.ndarray)
B = _model.restore_params(b_dir / 'params', restore_type=np.ndarray)
fa, fb = dict(flat(A)), dict(flat(B))
print('leaves', len(fa), len(fb), 'same keys', set(fa) == set(fb))
if set(fa) != set(fb):
    print('only A', sorted(set(fa) - set(fb))[:10]); print('only B', sorted(set(fb) - set(fa))[:10]); sys.exit(1)
bad = [k for k in fa if fa[k].shape != fb[k].shape or fa[k].dtype != fb[k].dtype]
print('shape or dtype mismatches', len(bad), bad[:5])
if bad: sys.exit(1)
print('dtypes', sorted({str(v.dtype) for v in fa.values()}), 'parameters', sum(v.size for v in fa.values()))
groups = {}
same = 0
for k in fa:
    x, y = fa[k].astype(np.float64), fb[k].astype(np.float64)
    d2, n2 = float(((x - y) ** 2).sum()), float((x ** 2).sum())
    same += d2 == 0.0
    g = '/'.join(k[:2])
    s = groups.setdefault(g, [0.0, 0.0, 0]); s[0] += d2; s[1] += n2; s[2] += 1
print('identical leaves', same, 'of', len(fa))
for g, (d2, n2, n) in sorted(groups.items()):
    print(f'  {g:50s} leaves {n:4d}  |A-B|/|A| {np.sqrt(d2 / max(n2, 1e-30)):.4f}')
tot = [sum(s[0] for s in groups.values()), sum(s[1] for s in groups.values())]
print(f'total |A-B|/|A| {np.sqrt(tot[0] / tot[1]):.4f}')
if out is None: sys.exit(0)

def mix(x, y):
    if isinstance(x, dict): return {k: mix(x[k], y[k]) for k in x}
    return ((1.0 - alpha) * x.astype(np.float32) + alpha * y.astype(np.float32)).astype(x.dtype)
M = mix(A, B)
del A, B
if out.exists(): sys.exit(f'{out} exists')
out.mkdir(parents=True)
with ocp.PyTreeCheckpointer() as c:
    c.save(out / 'params', {'params': M})
shutil.copytree(a_dir / 'assets', out / 'assets')
R = dict(flat(_model.restore_params(out / 'params', restore_type=np.ndarray)))
fm = dict(flat(M))
worst = max(float(np.abs(R[k].astype(np.float64) - fm[k].astype(np.float64)).max()) for k in fm)
chk = max(float(np.abs(fm[k].astype(np.float64) - ((1 - alpha) * fa[k].astype(np.float64) + alpha * fb[k].astype(np.float64))).max()) for k in list(fm)[:50])
print('saved', out, 'leaves', len(R), 'max |restored - mixed|', worst, 'mix check', chk, 'alpha', alpha)
print('SOUP OK' if worst == 0.0 and set(R) == set(fm) else 'SOUP FAILED')
