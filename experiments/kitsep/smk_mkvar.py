"""Create a wrapper candidate cand_smk_<tag>.py with config overrides:  smk_mkvar.py <tag> '<json>'"""
import sys
tag, js = sys.argv[1], sys.argv[2]
open(f"experiments/kitsep/cand_smk_{tag}.py", "w").write(f'''import sys; sys.path.insert(0, "experiments/kitsep")
import cand_synthmask_kitmask as _m
NAME = "synthmask_kitmask variant {tag}"; USES_GPU = False
separate_kit = _m.make({js})
''')
