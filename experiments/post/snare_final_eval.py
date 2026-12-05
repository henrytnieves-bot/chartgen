"""Authoritative before/after: run chartgen.post_snare.apply on real items (decoded + quantised notes) and score against the human expert charts.
Usage: snare_final_eval.py A,B tune_small,holdout_small,val   -> OUT/final_<key>_<split>.json"""
import sys; sys.path.insert(0, "experiments/post")
import json, pickle
from snare_lib import *
import chartgen.post_snare as ps
from chartgen.post import GHOST
from chartgen.events import prf

GT = pickle.load(open(OUT / 'snare_dyn_gt.pkl', 'rb'))

def run(key, split, md5s):
    gq = np.zeros(4, np.int64)  # ghost-marking songs: flagged&GT-ghost, flagged, GT-ghost matched, matched notes
    gsongs = 0
    pc_b = np.zeros((8, 3), np.int64); pc_a = np.zeros((8, 3), np.int64); lenient = np.zeros(3, np.int64)
    ng = nd = nsn = n = 0; ghost_songs = []; ghost_tp = 0; drop_tp = 0
    for m in md5s:
        it = load_item(key, m)
        if it is None: continue
        n += 1
        out = ps.apply(it["notes"], it["ctx"])
        pc_b += counts(it["notes"], it["ref"]); pc_a += counts(out, it["ref"])
        sn_b = [x for x in it["notes"] if x.pad == Pad.SNARE]; sn_a = [x for x in out if x.pad == Pad.SNARE]
        gh = [x for x in sn_a if x.dyn == GHOST]
        nsn += len(sn_b); ng += len(gh); nd += len(sn_b) - len(sn_a); ghost_songs.append(len(gh))
        r = np.sort(it["ref"].times[it["ref"].pads == 1])
        mk = match_mask(np.array([x.time for x in sn_a]), r) if sn_a else np.zeros(0, bool)
        ghost_tp += int(sum(mk[i] for i, x in enumerate(sn_a) if x.dyn == GHOST))
        kept_t = {x.time for x in sn_a}
        dropped = [x for x in sn_b if x.time not in kept_t]
        if dropped:
            mb = match_mask(np.array([x.time for x in sn_b]), r); drop_tp += int(sum(mb[i] for i, x in enumerate(sn_b) if x.time not in kept_t))
        g = GT.get(m)
        if g is not None and (g == 1).sum() >= 10 and sn_a:
            jo = match_pairs(np.array([x.time for x in sn_a]), r); ok = jo >= 0
            isg0 = np.array([x.dyn == GHOST for x in sn_a], bool); dy = np.where(ok, g[np.maximum(jo, 0)], -1)
            gq += (int((isg0 & (dy == 1)).sum()), int((isg0 & ok).sum()), int((dy == 1).sum()), int(ok.sum())); gsongs += 1
        isg = np.array([x.dyn == GHOST for x in sn_a], bool)
        lenient += (int(mk[~isg].sum() + mk[isg].sum()), int((~isg).sum() + (isg & mk).sum()), len(r))
    f = lambda c: [round(x, 4) for x in prf(*c)]
    res = dict(key=key, split=split, songs=n, snare_before=f(pc_b[1]), snare_after=f(pc_a[1]), snare_after_ghosts_optional=f(lenient),
               overall_before=round(prf(*pc_b.sum(0))[2], 4), overall_after=round(prf(*pc_a.sum(0))[2], 4),
               snares_per_song=round(nsn / n, 1), ghosts_per_song=round(ng / n, 2), dropped_per_song=round(nd / n, 2),
               ghost_frac_of_snares=round(ng / max(nsn - nd, 1), 3), ghost_matches_human_snare=round(ghost_tp / max(ng, 1), 3),
               dropped_that_were_human_snares=round(drop_tp / max(nd, 1), 3), ghost_per_song_median=float(np.median(ghost_songs)),
               ghost_vs_human_ghost=dict(songs=gsongs, flagged_matched=int(gq[1]), precision=round(gq[0] / max(gq[1], 1), 3), recall=round(gq[0] / max(gq[2], 1), 3), human_ghost_share_of_matched=round(gq[2] / max(gq[3], 1), 3)), other_pads_unchanged=bool((pc_b[[0, 2, 3, 4, 5, 6, 7]] == pc_a[[0, 2, 3, 4, 5, 6, 7]]).all()))
    return res

if __name__ == "__main__":
    sp = split_md5s()
    for key in sys.argv[1].split(","):
        for name in sys.argv[2].split(","):
            r = run(key, name, sp[name]); json.dump(r, open(OUT / f"final_{key}_{name}.json", "w"), indent=1); print(json.dumps(r), flush=True)
