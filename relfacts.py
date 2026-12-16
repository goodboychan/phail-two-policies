"""Facts of an image for a comparison: environment, file hashes of code and weights, installed packages."""
import hashlib, os, subprocess, sys
for k in sorted(os.environ):
    if k.startswith(('MOLMOBOT_', 'PI05_', 'HF_', 'TRANSFORMERS_', 'PYTHON')) and k not in ('PYTHON_SHA256',): print('env', k, os.environ[k])
roots = ['/opt/molmobot-serving', '/opt/molmobot', '/opt/molmobot-ckpt', '/opt/hf', '/opt/molmobot-pick-delta', '/opt/positronic', '/openpi']
for root in roots:
    for d, dirs, files in os.walk(root):
        dirs[:] = sorted(x for x in dirs if x not in ('__pycache__', '.git', '.venv')); 
        for f in sorted(files):
            p = os.path.join(d, f)
            if os.path.islink(p): print('link', p, os.readlink(p)); continue
            h = hashlib.md5()
            with open(p, 'rb') as fh:
                for blk in iter(lambda: fh.read(1 << 24), b''): h.update(blk)
            print('file', p, os.path.getsize(p), h.hexdigest())
code = "import importlib.metadata as m; print('\\n'.join(sorted({(d.metadata['Name'] or '?').lower() + '==' + d.version for d in m.distributions()})))"
for name, py in (('molmobot-venv', '/opt/molmobot-venv/bin/python'), ('pi05-venv', '/.venv/bin/python')):
    out = subprocess.run([py, '-c', code], capture_output=True, text=True)
    for line in out.stdout.splitlines(): print('pkg', name, line)
    if out.returncode: print('pkg', name, 'FAILED', out.stderr[-200:])
