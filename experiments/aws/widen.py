"""Function-preserving widening of a trained 1x DrumPolicy to a w-times wider one (conv channels 32/64 -> 32w/64w, GRU 60 -> 60w).
The original weights occupy the first channels / hidden units; every weight that would let a NEW unit influence an OLD unit or the output is zero,
and the new units themselves keep their normal random initialisation. So at step 0 the wide model computes exactly what the 1x model does (in eval
mode, and for the old units in train mode too), and the extra capacity becomes useful as soon as training moves those zero weights.
Self-test:  .venv/bin/python experiments/aws/widen.py"""
import sys, types
import torch, torch.nn as nn


def widen(small, big):
    """small: trained 1x DrumPolicy-like module; big: freshly initialised wider module of the same architecture. Modifies and returns big."""
    with torch.no_grad():
        # ---- CNN blocks: Conv, ReLU, BN, Conv, ReLU, BN, pool, dropout
        for bs, bb in zip(small.cnn_blocks, big.cnn_blocks):
            for ls, lb in zip(bs, bb):
                if isinstance(ls, nn.Conv2d):
                    co, ci = ls.weight.shape[:2]
                    lb.weight[:co, ci:] = 0; lb.weight[:co, :ci] = ls.weight; lb.bias[:co] = ls.bias
                elif isinstance(ls, nn.BatchNorm2d):
                    c = ls.num_features
                    lb.weight[:c] = ls.weight; lb.bias[:c] = ls.bias; lb.running_mean[:c] = ls.running_mean; lb.running_var[:c] = ls.running_var
        Cs = small.cnn_blocks[-1][0].out_channels; Cb = big.cnn_blocks[-1][0].out_channels
        # ---- GRUs (gate order r, z, n). Input index maps: layer 0 input is [freq, channel] flattened; later layers are [fwd(H), bwd(H)]
        for li, (gs, gb) in enumerate(zip(small.gru_layers, big.gru_layers)):
            Hs, Hb = gs.hidden_size, gb.hidden_size; In_s = gs.input_size
            if li == 0:
                nf = In_s // Cs; assert nf * Cs == In_s and nf * Cb == gb.input_size
                imap = torch.tensor([f * Cb + c for f in range(nf) for c in range(Cs)])
            else:
                Hp_s, Hp_b = In_s // 2, gb.input_size // 2
                imap = torch.cat([torch.arange(Hp_s), Hp_b + torch.arange(Hp_s)])
            rows = torch.cat([g * Hb + torch.arange(Hs) for g in range(3)])          # old units' rows in the wide gate blocks
            for sfx in ("", "_reverse"):
                wi_s, wh_s = getattr(gs, f"weight_ih_l0{sfx}"), getattr(gs, f"weight_hh_l0{sfx}")
                wi_b, wh_b = getattr(gb, f"weight_ih_l0{sfx}"), getattr(gb, f"weight_hh_l0{sfx}")
                wi_b[rows] = 0; wi_b[rows[:, None], imap[None, :]] = wi_s
                wh_b[rows] = 0; wh_b[rows[:, None], torch.arange(Hs)[None, :]] = wh_s
                getattr(gb, f"bias_ih_l0{sfx}")[rows] = getattr(gs, f"bias_ih_l0{sfx}")
                getattr(gb, f"bias_hh_l0{sfx}")[rows] = getattr(gs, f"bias_hh_l0{sfx}")
        # ---- head
        Hs, Hb = small.gru_layers[-1].hidden_size, big.gru_layers[-1].hidden_size
        big.head.weight.zero_(); big.head.weight[:, :Hs] = small.head.weight[:, :Hs]; big.head.weight[:, Hb:Hb + Hs] = small.head.weight[:, Hs:]
        big.head.bias.copy_(small.head.bias)
    return big


if __name__ == "__main__":
    sys.path.insert(0, "experiments"); sys.path.insert(0, "experiments/capacity")
    from size_common import build
    from chartgen.model import DrumPolicy
    torch.manual_seed(0)
    for src in ("adtof", "sft_big"):
        s = DrumPolicy(adtof_init=(src == "adtof"))
        if src == "sft_big":
            s.load_state_dict(torch.load("/Volumes/maxone/chartgen/checkpoints/sft_big.pt", map_location="cpu", weights_only=False)["state_dict"])
        for w in (2, 4):
            b = widen(s, build(float(w))); s.eval(); b.eval(); x = torch.randn(2, 300, 84) * 0.5 + 0.3
            with torch.no_grad(): d = (s(x) - b(x)).abs().max().item(); ref = s(x).abs().mean().item()
            # the new units must be alive (non-zero activations) and trainable (non-zero gradient on the zeroed head columns)
            b.train(); y = b(x); y.sum().backward(); Hs, Hb = 60, 60 * w
            g_new = b.head.weight.grad[:, Hs:Hb].abs().mean().item()
            print(f"{src} -> {w}x: max |logit difference| {d:.2e} (mean |logit| {ref:.2f}); params {sum(p.numel() for p in b.parameters())}; mean |grad| on new head weights {g_new:.3f}")
