"""Candidate drumsep6_gate: Demucs drum stem -> MDX23C DrumSep 6-stem re-sum with kit-coverage residual gating. Settings: see drumsep6_core.DEFAULT."""
import json, os
from drumsep6_core import separate_kit_cfg
NAME = "DrumSep MDX23C 6-stem re-sum + kit-coverage residual gate (final settings)"
USES_GPU = False  # demucs stage takes gpu_slot itself; MDX runs on CPU
# chosen on DEV (DEV numbers in the task report): coverage gate (r=sum|S_k|/|X| from 0.7->0, 1.0->1, no floor) + toms-stem pitch-height gate
CFG = dict(source="demucs", passes=1, gate="cover", lo=0.7, hi=1.0, floor=0.0, pitch=1, c_lo=180, c_hi=300, pitch_floor=0.0)


def separate_kit(wav, device, **kw):
    return separate_kit_cfg(wav, device, CFG)
