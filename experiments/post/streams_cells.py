"""Fills by cell with the stage's parameters: count, human-has rate (q), songs. Usage: streams_cells.py <split>"""
import sys
sys.path.insert(0, "experiments/post")
import numpy as np
from streams_table import table
from chartgen import post_streams as PS
split = sys.argv[1]
for w in "AB":
    rows = table(split, w)
    for cell, th in PS.PARAMS["theta"].items():
        for per in (0, 1):
            r = [x for x in rows if x["cell"] == cell and x["period"] == per]
            f = [x for x in r if x["p"] >= th[per]]
            if r: print(f"{split} {w} {cell:13s} per={per} holes={len(r):4d} fills={len(f):4d} q_fills={np.mean([x['has'] for x in f]) if f else float('nan'):.2f} songs_fill={len({x['song'] for x in f})}")
