"""Train the synthmask_kitmask network.   .venv/bin/python experiments/kitsep/smk_train.py [--steps N] [--tag name]
MPS inside gpu_slot, batch 12 x 2.56 s.  Validation: fixed 10% held-out kit files / percussion clips; reports oracle-IRM SI-SDR upper bound."""
import argparse, os, sys, time, json, resource
os.environ.setdefault("CHARTGEN_GPU_SLOTS", "2"); os.environ.setdefault("CHARTGEN_CACHE", "/Volumes/maxone/chartgen/cache_big")
sys.path.insert(0, "experiments"); sys.path.insert(0, "experiments/kitsep"); sys.path.insert(0, "src")
import numpy as np, torch, torch.nn.functional as Fn
import common
import smk_lib as L

ap = argparse.ArgumentParser()
ap.add_argument("--steps", type=int, default=6000); ap.add_argument("--bs", type=int, default=12)
ap.add_argument("--tag", default="v1"); ap.add_argument("--lr", type=float, default=2e-3); ap.add_argument("--nval", type=int, default=240)
ap.add_argument("--init", default=None); ap.add_argument("--p_real", type=float, default=0.0)
ap.add_argument("--workers", type=int, default=2); ap.add_argument("--device", default="mps")
a = ap.parse_args()
OUT = L.POOL + f"net_{a.tag}.pt"


def sisdr(e, r):
    e = e - e.mean(-1, keepdim=True); r = r - r.mean(-1, keepdim=True)
    t = (e * r).sum(-1, keepdim=True) / ((r * r).sum(-1, keepdim=True) + 1e-9) * r
    return 10 * torch.log10((t ** 2).sum(-1) / (((e - t) ** 2).sum(-1) + 1e-9) + 1e-9)


def prep(k, p, dev):
    X = L.stft((k + p)); K = L.stft(k); P = L.stft(p)
    mx, mk, mp = X.abs(), K.abs(), P.abs()
    sc = L.scale_of(mx)
    irm = (mk / (mk + mp + 1e-8))[:, : L.NB]
    irm = torch.where((mk + mp)[:, : L.NB] < 1e-6 * sc[:, None, None], torch.ones_like(irm), irm)
    return X, mx, mk, sc, irm


def main():
    dev = a.device
    tr = L.SynthSet("train", a.steps * a.bs, p_real=a.p_real)
    va = L.SynthSet("val", a.nval, fixed=True, seed=123)
    dl = torch.utils.data.DataLoader(tr, a.bs, num_workers=a.workers, drop_last=True, persistent_workers=True, prefetch_factor=3)
    vl = torch.utils.data.DataLoader(va, 8, num_workers=1)
    vr = torch.utils.data.DataLoader(L.SynthSet("val", a.nval, fixed=True, seed=77, p_real=1.0), 8, num_workers=1) if a.p_real > 0 else None
    net = L.KitMaskNet()
    if a.init: net.load_state_dict(torch.load(L.POOL + f'net_{a.init}.pt', map_location='cpu')['sd'])
    net = net.to(dev)
    print("params", sum(p.numel() for p in net.parameters()), flush=True)
    opt = torch.optim.AdamW(net.parameters(), a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.steps, pct_start=0.05)

    def evaluate():
        v = evaluate1(vl, "")
        if vr is not None: v.update(evaluate1(vr, "real_"))
        return v

    def evaluate1(vl, pre):
        net.eval(); r = {"mix": [], "model": [], "oracle_irm": []}; n = L.LEN
        with torch.no_grad():
            for k, p in vl:
                k, p = k.to(dev), p.to(dev)
                X, mx, mk, sc, irm = prep(k, p, dev)
                m = torch.sigmoid(net(L.feat(mx, sc)))
                keep = (k.abs().amax(1) > 0)
                for name, mm in (("model", m), ("oracle_irm", irm)):
                    Y = X * torch.cat([mm, mm[:, -1:]], 1)
                    y = L.istft(Y, n)
                    r[name].append(sisdr(y, k)[keep].cpu())
                r["mix"].append(sisdr(k + p, k)[keep].cpu())
        net.train()
        return {pre + kk: float(torch.cat(v).mean()) for kk, v in r.items()}

    with common.gpu_slot() as slot:
        print("gpu slot", slot, flush=True)
        t0 = time.time(); net.train(); ema = None
        for step, (k, p) in enumerate(dl):
            k, p = k.to(dev), p.to(dev)
            with torch.no_grad():
                X, mx, mk, sc, irm = prep(k, p, dev)
                fx = L.feat(mx, sc)
                lk = torch.log10(mk[:, : L.NB] / sc[:, None, None] + 1e-3)
            lg = net(fx)
            m = torch.sigmoid(lg)
            bce = Fn.binary_cross_entropy_with_logits(lg, irm)
            lm = torch.log10(m * mx[:, : L.NB] / sc[:, None, None] + 1e-3)
            l1 = (lm - lk).abs().mean()
            loss = bce + l1
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step(); sched.step()
            ema = loss.item() if ema is None else 0.98 * ema + 0.02 * loss.item()
            if step % 100 == 0:
                print(f"step {step} loss {ema:.4f} bce {bce.item():.4f} l1 {l1.item():.4f} t {time.time() - t0:.0f}s rss {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9:.2f}GB", flush=True)
            if (step + 1) % 1000 == 0 or step + 1 == a.steps:
                v = evaluate(); print("VAL", step + 1, json.dumps(v), flush=True)
                torch.save({"sd": net.state_dict(), "step": step + 1, "val": v}, OUT)
            if step + 1 >= a.steps: break
    print("done", time.time() - t0, "s", flush=True)


if __name__ == '__main__':
    main()
