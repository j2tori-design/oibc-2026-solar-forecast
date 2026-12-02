"""data/ens/*.npz (GEFS 평균·표준편차, GFS 직전 18Z) → 시각(ts)별 공통 피처. 모든 발전소에 같은 값.

- 대상일 D ← 파일명 = D-1. Last-Modified 최댓값이 D-1 08:00 UTC 이후면 그날 결측.
- 평균(avg)·GFS18: 누적 평균 → 3시간 블록 평균 환산, 블록 (l-3, l] → 해당 3개 우측닫힘 ts에 같은 값.
- 표준편차(spr): 누적 창의 표준편차는 선형 환산이 안 되므로 원값을 그대로 블록에 배정(근사).
- 공간: 일사량 평균은 고정 1°상자 42개 + 영역평균, 나머지는 고정 6권역 + 영역평균.
"""
import os, glob
import numpy as np, pandas as pd
from gfs25_features import _fine, _coarse, _hourly, TZ

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", "ens")


def one_day(fn):
    d1 = pd.Timestamp(os.path.basename(fn)[:8], tz="UTC")
    z = np.load(fn)
    if max(pd.to_datetime(list(z["lastmod"]), utc=True)) >= d1 + pd.Timedelta(hours=8):
        return None
    lat, lon = z["lat"], z["lon"]
    tgt = (d1 + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    ts = pd.date_range(f"{tgt} 01:00", periods=24, freq="h", tz=TZ)
    feats = {}
    for tag, base in (("avg", d1), ("spr", d1), ("g18", d1 - pd.Timedelta(hours=6))):
        leads = list(z[f"leads_{tag}"])
        for v in ("DSWRF", "TCDC"):
            A = z[f"{v}_{tag}"]
            B = A if tag == "spr" else _hourly(A, leads, z[f"win_{v}_{tag}"], 3)
            pre = f"e_{tag}_{v.lower()}"
            f = _fine(B, lat, lon, pre) if (tag == "avg" and v == "DSWRF") else _coarse(B, lat, lon, pre)
            for k, val in f.items():
                s = pd.Series(np.nan, index=ts)
                for i, l in enumerate(leads):
                    for h in (l - 2, l - 1, l):
                        t = (base + pd.Timedelta(hours=int(h))).tz_convert(TZ)
                        if t in s.index:
                            s[t] = val[i]
                feats[k] = s
    out = pd.DataFrame(feats)
    # 파생: 앙상블 상대 불확실성, 두 실행 간 차이
    out["e_dswrf_relspr"] = out["e_spr_dswrf_all"] / (out["e_avg_dswrf_all"] + 20)
    out["e_g18_minus_avg"] = out["e_g18_dswrf_all"] - out["e_avg_dswrf_all"]
    return out


def load_ens(index: pd.DatetimeIndex) -> pd.DataFrame:
    from concurrent.futures import ThreadPoolExecutor
    files = sorted(f for f in glob.glob(os.path.join(RAW, "*.npz")) if not f.endswith(".tmp.npz"))
    with ThreadPoolExecutor(8) as ex:
        rows = [r for r in ex.map(one_day, files) if r is not None]
    g = pd.concat(rows).astype("float32")
    g = g[~g.index.duplicated()]
    return g.reindex(index)


if __name__ == "__main__":
    g = load_ens(pd.date_range("2021-06-01 01:00", "2026-06-01 00:00", freq="h", tz=TZ))
    h = g.index.hour; day = (h >= 9) & (h <= 16)
    print(g.shape, "주간 결측:", g[["e_avg_dswrf_all", "e_spr_dswrf_all", "e_g18_dswrf_all"]][day].isna().mean().round(4).to_dict())
    te = g.index >= pd.Timestamp("2025-06-01 01:00", tz=TZ)
    print("평가기간 주간 결측:", g[["e_avg_dswrf_all", "e_g18_dswrf_all"]][day & te].isna().mean().round(4).to_dict())
