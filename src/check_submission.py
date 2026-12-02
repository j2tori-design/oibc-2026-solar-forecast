"""제출 전 형식 검증 (공지 1·11항 기준).

    python src/check_submission.py out/composition.csv out/forecast_v1.csv
"""
import sys
import numpy as np, pandas as pd
sys.path.insert(0, __import__("os").path.dirname(__file__))
from common import *

comp_p, fc_p = sys.argv[1], sys.argv[2]
sites = load_sites(); ok = True
def chk(cond, msg):
    global ok
    print(("OK   " if cond else "FAIL ") + msg); ok &= bool(cond)

c = pd.read_csv(comp_p)
chk(list(c.columns) == ["site_id", "group"], f"composition 열 {list(c.columns)}")
chk(len(c) == 253 and c.site_id.is_unique, f"composition 253행·중복없음 ({len(c)})")
chk(set(c.site_id) == set(sites.site_id), "sites.csv 253개소와 일치")
chk(set(c.group) <= {"G1", "G2"}, f"그룹 값 {sorted(set(c.group))}")
cap = c.merge(sites[["site_id", "capacity_kw"]]).groupby("group").capacity_kw.sum()
chk((cap >= 20000).all() and len(cap) == 2, f"그룹 용량 {cap.round(1).to_dict()} (각 ≥20,000)")

f = pd.read_csv(fc_p)
chk(list(f.columns) == ["group", "ts", "forecast_kwh"], f"forecast 열 {list(f.columns)}")
chk(len(f) == 17520, f"forecast 17,520행 ({len(f)})")
v = pd.to_numeric(f.forecast_kwh, errors="coerce")
chk(v.notna().all() and np.isfinite(v).all() and (v >= 0).all(), "음수·빈값·무한대 없음")
chk(f.ts.str.endswith("+09:00").all(), "ts에 +09:00 시간대 표기")
smp = pd.read_csv(f"{DATA}/smp.csv")
for g in ("G1", "G2"):
    chk(list(f.ts[f.group == g]) == list(smp.ts), f"{g} 시각이 smp.csv 8,760행과 정확히 일치")
chk(not f.duplicated(["group", "ts"]).any(), "(group, ts) 중복 없음")
print("\n결과:", "통과" if ok else "실패")
sys.exit(0 if ok else 1)
