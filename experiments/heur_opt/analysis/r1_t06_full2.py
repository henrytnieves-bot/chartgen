import sys
sys.argv=[sys.argv[0],"tune"]
import r1_t06_sweep as S
for pr in (0,.02,.03,.05): print("support+protect",pr, S.run(dict(thr=.14,minlen=3,phase="support",protect=pr)))
