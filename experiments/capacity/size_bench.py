"""Speed benchmark of width-scaled ADTOF CRNN on MPS (random data). Usage: size_bench.py NAME w batch L cin steps  [NAME w batch L cin steps ...]
Writes lines to OUT/speed_raw.jsonl. Phases (fwd-CNN, fwd-GRU+head, backward, optimiser, data) timed with explicit syncs in a separate short profile."""
import sys, os, json, time, ctypes, math
sys.path.insert(0, "experiments"); sys.path.insert(0, "experiments/heur_opt")
import numpy as np, torch, torch.nn as nn
from pathlib import Path
from chartgen.model import N_BINS
from chartgen.labels import N_CLASSES
from chartgen.train_sft import masked_bce, spec_augment
from common import gpu_slot
OUT = Path("/Volumes/maxone/chartgen/capacity/size")
_lp = ctypes.CDLL("/usr/lib/libproc.dylib")
def footprint():
    b = (ctypes.c_uint64 * 40)(); _lp.proc_pid_rusage(os.getpid(), 2, ctypes.byref(b)); return b[9] / 2**30

class Net(nn.Module):
    def __init__(s, w, cin):
        super().__init__()
        from adtof_pytorch.model import ADTOFFrameRNN
        b = ADTOFFrameRNN(n_bins=N_BINS, n_channels=cin, conv_filters=[round(32*w), round(64*w)], gru_units=[round(60*w)]*3, context=9, output_classes=5)
        s.cnn_blocks, s.gru_layers = b.cnn_blocks, b.gru_layers; s.head = nn.Linear(b.output_layer.in_features, N_CLASSES)
    def _cnn(s, x):  # x [b,T,84,cin] or [b,T,84]
        h = x.permute(0, 3, 1, 2) if x.dim() == 4 else x.unsqueeze(1)
        for blk in s.cnn_blocks: h = blk(h)
        B, C, T, F = h.shape; return h.permute(0, 2, 3, 1).reshape(B, T, F*C)
    def cnn(s, x):   # CKPT_CHUNK>0: the CNN runs in chunks of that many crops, each gradient-checkpointed (recomputed in backward) -> bounded activation/driver memory
        if CH > 0 and s.training and x.shape[0] > CH:
            return torch.cat([torch.utils.checkpoint.checkpoint(s._cnn, c, use_reentrant=False) for c in x.split(CH)], 0)
        return s._cnn(x)
    def rnn(s, h):
        for g in s.gru_layers: h, _ = g(h)
        return s.head(h)
    def forward(s, x): return s.rnn(s.cnn(x))

import torch.utils.checkpoint
CH = int(os.environ.get('CKPT_CHUNK', '0'))
dev = "mps"; sync = torch.mps.synchronize
def run(name, w, B, L, cin, steps, profile=False):
    torch.manual_seed(0); m = Net(w, cin).to(dev); P = sum(p.numel() for p in m.parameters())
    opt = torch.optim.AdamW(m.parameters(), lr=3e-4 * math.sqrt(B / 16), weight_decay=1e-4)
    rng = np.random.default_rng(0)
    def data():
        x = torch.rand(B, L, 84, cin) if cin > 1 else torch.rand(B, L, 84)
        if cin == 1: x = spec_augment(x, rng)
        y = (torch.rand(B, L, 8) < 0.02).float(); mk = torch.ones(B, L, 8); return x, y, mk
    def step():
        x, y, mk = data(); x, y, mk = x.to(dev), y.to(dev), mk.to(dev)
        loss = masked_bce(m(x), y, mk); opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step(); return loss.item()
    for _ in range(12): step()
    sync(); t = time.time()
    for _ in range(steps): step()
    sync(); dt = time.time() - t
    r = {"name": name, "w": w, "batch": B, "L": L, "cin": cin, "params": P, "steps": steps, "steps_per_s": steps/dt, "crops_per_s": steps*B/dt,
         "frames_per_s": steps*B*L/dt, "footprint_gb": footprint(), "mps_alloc_gb": torch.mps.current_allocated_memory()/2**30, "mps_driver_gb": torch.mps.driver_allocated_memory()/2**30}
    if profile:
        ph = dict(data=0., fwd_cnn=0., fwd_gru=0., loss_bwd=0., clip_opt=0.); n = 25
        for _ in range(n):
            t0 = time.time(); x, y, mk = data(); x, y, mk = x.to(dev), y.to(dev), mk.to(dev); sync(); t1 = time.time()
            h = m.cnn(x); sync(); t2 = time.time(); z = m.rnn(h); sync(); t3 = time.time()
            loss = masked_bce(z, y, mk); opt.zero_grad(); loss.backward(); sync(); t4 = time.time()
            nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step(); sync(); t5 = time.time()
            for k, v in zip(ph, (t1-t0, t2-t1, t3-t2, t4-t3, t5-t4)): ph[k] += v / n
        r["phase_sec_per_step"] = ph
        # GRU-only backward split: time cnn backward alone vs gru backward alone
        x, y, mk = data(); x = x.to(dev); y = y.to(dev); mk = mk.to(dev)
        h = m.cnn(x).detach().requires_grad_(); sync(); t = time.time()
        for _ in range(10): masked_bce(m.rnn(h), y, mk).backward()
        sync(); r["gru_fwd_bwd_sec"] = (time.time() - t) / 10
    print(json.dumps(r), flush=True)
    with open(OUT / "speed_raw.jsonl", "a") as f: f.write(json.dumps(r) + "\n")

if __name__ == "__main__":
    a = sys.argv[1:]; prof = "--profile" in a; a = [x for x in a if x != "--profile"]
    with gpu_slot(print):
        for i in range(0, len(a), 6): run(a[i], float(a[i+1]), int(a[i+2]), int(a[i+3]), int(a[i+4]), int(a[i+5]), profile=prof)
