"""data/gfs25/*.npz → 시각(ts)별 공통 피처. 모든 발전소에 같은 값.

- 대상일 D ← D-1 00 UTC 실행. .idx Last-Modified 최댓값이 D-1 08:00 UTC 이후면 그날 결측.
- 평균 레코드: 누적 창(win)에서 1시간(0.25°) / 3시간(0.5°) 평균으로 환산.
  리드 l 블록 = 발행 + (l-1, l] UTC = 우측닫힘 ts와 정확히 일치 → 보간 없음.
- 순간값(PWAT, TMP, RH): 리드 시각 값 → 시간 구간 중앙으로 선형보간.
- 공간: 고정 영역(33~39N, 124~131E). 일사량·전운량은 1°상자 42개 + 영역평균/표준편차,
  보조 변수는 고정 6권역(위도 3줄 × 경도 2칸) + 영역평균. 발전소 위치·용량 미사용.
"""
import os, glob, datetime as dt
import numpy as np, pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", "gfs25")
TZ = "Asia/Seoul"
COARSE = [(a, b, c, e) for a, b in ((33, 35), (35, 37), (37, 39)) for c, e in ((124, 127.5), (127.5, 131))]


def _hourly(A, leads, win, step):
    """누적 평균 → step시간 블록 평균."""
    out = np.empty_like(A)
    for i, l in enumerate(leads):
        n = l - win[i]
        out[i] = A[i] if n == step else (n * A[i] - (n - step) * A[i - 1]) / step
    return out


def _fine(v, lat, lon, pre):
    f = {}
    for la in range(33, 39):
        for lo in range(124, 131):
            yi = (lat >= la) & (lat <= la + 1); xi = (lon >= lo) & (lon <= lo + 1)
            f[f"{pre}_{la}{lo}"] = v[:, yi][:, :, xi].mean(axis=(1, 2))
    f[f"{pre}_all"] = v.mean(axis=(1, 2)); f[f"{pre}_sd"] = v.std(axis=(1, 2))
    return f


def _coarse(v, lat, lon, pre):
    f = {}
    for k, (a, b, c, e) in enumerate(COARSE):
        yi = (lat >= a) & (lat <= b); xi = (lon >= c) & (lon <= e)
        f[f"{pre}_r{k}"] = v[:, yi][:, :, xi].mean(axis=(1, 2))
    f[f"{pre}_all"] = v.mean(axis=(1, 2))
    return f


def one_day(fn):
    issue = pd.Timestamp(os.path.basename(fn)[:8], tz="UTC")
    z = np.load(fn)
    if max(pd.to_datetime(list(z["lastmod"]), utc=True)) >= issue + pd.Timedelta(hours=8):
        return None
    tgt = (issue + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    ts = pd.date_range(f"{tgt} 01:00", periods=24, freq="h", tz=TZ)
    tsu = ts.tz_convert("UTC")
    out = pd.DataFrame(index=ts)
    # 0.25° 1시간 평균
    l25 = list(z["leads25"]); t25 = [issue + pd.Timedelta(hours=int(l)) for l in l25]
    for v in ("DSWRF", "TCDC"):
        H = _hourly(z[f"{v}25"], l25, z[f"win_{v}25"], 1)
        df = pd.DataFrame(_fine(H, z["lat25"], z["lon25"], f"g_{v.lower()}"), index=pd.DatetimeIndex(t25))
        out = out.join(df.set_axis(df.index.tz_convert(TZ)))
    # 0.5° 3시간 평균 → 블록 안 3시간에 같은 값
    l50 = list(z["leads50"])
    for v in ("LCDC", "MCDC", "HCDC"):
        H = _hourly(z[f"{v}50"], l50, z[f"win_{v}50"], 3)
        f = _coarse(H, z["lat50"], z["lon50"], f"g_{v.lower()}")
        rows = {}
        for i, l in enumerate(l50):
            for h in (l - 2, l - 1, l):
                rows[(issue + pd.Timedelta(hours=int(h))).tz_convert(TZ)] = {k: val[i] for k, val in f.items()}
        out = out.join(pd.DataFrame.from_dict(rows, orient="index"))
    # 순간값 → 구간 중앙 선형보간
    x = pd.DatetimeIndex([issue + pd.Timedelta(hours=int(l)) for l in l50]).as_unit("ns").asi8
    xq = (tsu - pd.Timedelta(minutes=30)).as_unit("ns").asi8
    for v in ("PWAT", "TMP", "RH"):
        f = _coarse(z[f"{v}50"], z["lat50"], z["lon50"], f"g_{v.lower()}")
        for k, val in f.items():
            out[k] = np.interp(xq, x, val)   # 범위 밖은 가장 가까운 리드 값
    # 파생: 영역 일사량의 앞뒤 시간, 대상일 합계·최대
    a = out["g_dswrf_all"]
    out["g_dswrf_all_prev"] = a.shift(1); out["g_dswrf_all_next"] = a.shift(-1)
    out["g_dswrf_all_daysum"] = a.sum(min_count=1); out["g_dswrf_all_daymax"] = a.max()
    out["g_tcdc_all_daymean"] = out["g_tcdc_all"].mean()
    return out


def load_gfs25(index: pd.DatetimeIndex) -> pd.DataFrame:
    from concurrent.futures import ThreadPoolExecutor
    files = sorted(glob.glob(os.path.join(RAW, "*.npz")))
    with ThreadPoolExecutor(8) as ex:
        rows = [r for r in ex.map(one_day, files) if r is not None]
    g = pd.concat(rows).astype("float32")
    g = g[~g.index.duplicated()]
    return g.reindex(index)


if __name__ == "__main__":
    g = load_gfs25(pd.date_range("2021-06-01 01:00", "2026-06-01 00:00", freq="h", tz=TZ))
    h = g.index.hour; day = (h >= 9) & (h <= 16)
    print(g.shape, "주간 결측:", round(g.g_dswrf_all[day].isna().mean(), 4))
    print("시간별 평균 DSWRF(6월):", g.g_dswrf_all[g.index.month == 6].groupby(h[g.index.month == 6]).mean().round(0).to_dict())
