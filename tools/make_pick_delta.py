"""The pick checkpoint (MolmoBot-Img-DROID) as a difference from the main one (MolmoBot-DROID), for serving-v32's
MOLMOBOT_PICK_DELTA. The language model's block matrices (att_proj, attn_out, ff_proj, ff_out: 3.6B weights) are stored
as the difference quantized per row: 'q5' = five levels (0, +-0.4528 s, +-1.510 s with s the row's spread; the Lloyd-Max
four levels for a normal, plus 0 for weights the training left unchanged in bf16), three digits a byte; 'q3' = three
levels (0, +-the row's mean |difference|), five digits a byte. Every other tensor that differs (the action expert, the
norms) is kept whole in bf16, except, with a rank, the action expert's matrices: their difference is low-rank (64
directions keep 73-92% of it), so they are stored as main + U V (pick_delta.pt 'lowrank'), added as x V^T U^T at run
time. The rest (vision backbone, token embedding) is the main checkpoint's. Usage (CPU, in the image):
make_pick_delta.py <main ckpt dir> <pick ckpt dir> <out dir> q5|q3 [action expert rank]"""
import os
import re
import shutil
import sys
import time

import torch

main_dir, pick_dir, out, fmt = sys.argv[1:5]
rank = int(sys.argv[5]) if len(sys.argv) > 5 else 0
LOWRANK = re.compile(r'^action_expert\.blocks\.\d+\..*\.weight$')
assert fmt in ('q5', 'q3')
MATRIX = re.compile(r'^transformer\.blocks\.\d+\.(att_proj|attn_out|ff_proj|ff_out)\.weight$')
torch.set_num_threads(12)
t0 = time.time()
main = torch.load(f'{main_dir}/model.pt', map_location='cpu', mmap=True, weights_only=True)
pick = torch.load(f'{pick_dir}/model.pt', map_location='cpu', mmap=True, weights_only=True)
assert set(main) == set(pick)
per_byte = 3 if fmt == 'q5' else 5
base = 5 if fmt == 'q5' else 3
weights = torch.tensor([base ** j for j in range(per_byte)], dtype=torch.int32)
deltas, own, shared, lowrank = {}, {}, [], {}
n_low = 0
low_err2 = low_d2 = 0.0
n_delta = n_own = n_shared = 0
err2 = d2 = w2 = 0.0
for key in main:
    m = main[key].to(torch.bfloat16)
    p = pick[key].to(torch.bfloat16)
    if torch.equal(m, p):
        shared.append(key)
        n_shared += p.numel()
        continue
    if rank and LOWRANK.match(key) and p.dim() == 2 and min(p.shape) >= 256:
        d = p.float() - m.float()
        u, sv, vh = torch.linalg.svd(d, full_matrices=False)
        lowrank[key] = {'u': (u[:, :rank] * sv[:rank]).to(torch.bfloat16).contiguous(), 'v': vh[:rank].to(torch.bfloat16).contiguous()}
        low_err2 += float(sv[rank:].pow(2).sum())
        low_d2 += float(sv.pow(2).sum())
        n_low += p.numel()
        continue
    if not MATRIX.match(key):
        own[key] = p.clone()
        n_own += p.numel()
        continue
    d = p.float() - m.float()
    if fmt == 'q5':
        s = d.std(dim=1, keepdim=True)
        digit = torch.where(d.abs() > 0.9816 * s, 3, 1) + (d < 0).int()
        scale = s
    else:
        scale = d.abs().mean(dim=1, keepdim=True)
        digit = 1 + (d < 0).int()
    digit = torch.where(d == 0, 0, digit).int()
    rows, cols = d.shape
    pad = (-cols) % per_byte
    if pad:
        digit = torch.nn.functional.pad(digit, (0, pad))
    packed = (digit.view(rows, -1, per_byte) * weights).sum(dim=2).to(torch.uint8)
    deltas[key] = {'packed': packed.contiguous(), 'scale': scale.squeeze(1).to(torch.bfloat16)}
    n_delta += p.numel()
    # The reconstruction serving-v32 makes (bf16 levels times the bf16 scale, added to the bf16 main weights).
    if fmt == 'q5':
        levels = torch.tensor([0.0, 0.4528, -0.4528, 1.510, -1.510]).to(torch.bfloat16).float()
    else:
        levels = torch.tensor([0.0, 1.0, -1.0])
    approx = levels[torch.where(d == 0, 0, digit[:, :cols]).long()] * deltas[key]['scale'].float()[:, None]
    rebuilt = (m.float() + approx).to(torch.bfloat16).float()
    err2 += float((rebuilt - p.float()).pow(2).sum())
    d2 += float(d.pow(2).sum())
    w2 += float(p.float().pow(2).sum())
os.makedirs(out, exist_ok=True)
shutil.copy(f'{pick_dir}/config.yaml', f'{out}/config.yaml')
torch.save({'format': fmt, 'per_byte': per_byte, 'deltas': deltas, 'own': own, 'shared': shared, 'lowrank': lowrank}, f'{out}/pick_delta.pt')
size = os.path.getsize(f'{out}/pick_delta.pt')
print(f'{fmt}: {len(deltas)} matrices as differences ({n_delta / 1e9:.2f}B weights), {len(own)} tensors whole '
      f'({n_own / 1e9:.2f}B), {len(shared)} shared with main ({n_shared / 1e9:.2f}B); file {size / 2**30:.2f} GiB')
print(f'rebuilt matrices: error {(err2 / d2) ** 0.5:.3f} of the difference, {(err2 / w2) ** 0.5:.4f} of the weights '
      f'(main alone: {(d2 / w2) ** 0.5:.4f}); {time.time() - t0:.0f} s')
if rank:
    size = sum(e['u'].numel() + e['v'].numel() for e in lowrank.values()) * 2
    print(f'action expert: {len(lowrank)} matrices ({n_low / 1e9:.2f}B weights) as rank {rank} ({size / 2**30:.2f} GiB), '
          f'{(low_err2 / low_d2) ** 0.5:.3f} of their difference left out')
