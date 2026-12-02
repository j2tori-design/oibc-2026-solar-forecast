"""GFS 다운로드 결과(data/gfs/*.npz) → 시각(ts)별 공통 피처. 모든 발전소에 같은 값으로 붙인다.

- 대상일 D ← 발행일 D-1 00 UTC 실행. 파일 LastModified 최댓값이 D-1 08:00 UTC(=17:00 KST) 이후면 그날은 결측 처리.
- 평균값(18시 UTC 기준 누적 평균)을 3시간 블록 평균으로 환산 → 블록 중심 사이 선형보간으로 시간별 값.
- 공간 요약: 고정 영역(33~39N, 124~131E)을 1°×1° 상자 42개로 나눈 평균 + 영역 전체 평균. 발전소 위치·용량 미사용.
"""
import os, glob, datetime as dt
import numpy as np, pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", "gfs")
TZ = "Asia/Seoul"


def _blocks(A, leads):
    """누적 평균(18 UTC 기준 6시간 창) → 3시간 블록 평균. leads=[21,24,...,36]."""
    out = np.empty_like(A)
    for i, l in enumerate(leads):
        k = ((l - 18) % 6) // 3 or 2          # 창 안에서 몇 번째 3시간인지 (21→1, 24→2, 27→1 ...)
        out[i] = A[i] if k == 1 else 2 * A[i] - A[i - 1]
    return out


def _boxes(v, lat, lon):
    """v: (..., nlat, nlon) → 상자 평균 dict."""
    feats = {}
    for la in range(33, 39):
        for lo in range(124, 131):
            yi = (lat >= la) & (lat <= la + 1); xi = (lon >= lo) & (lon <= lo + 1)
            feats[f"{la}{lo}"] = v[..., yi, :][..., :, xi].mean(axis=(-2, -1))
    feats["all"] = v.mean(axis=(-2, -1))
    return feats


def load_gfs(index: pd.DatetimeIndex) -> pd.DataFrame:
    rows = []
    for f in sorted(glob.glob(os.path.join(RAW, "*.npz"))):
        issue = dt.datetime.strptime(os.path.basename(f)[:8], "%Y%m%d")
        z = np.load(f)
        lm = max(pd.to_datetime(list(z["lastmod"]), utc=True))
        if lm >= pd.Timestamp(issue, tz="UTC") + pd.Timedelta(hours=8):
            continue                                   # 예측시점 이후 공개 → 사용 안 함
        leads = list(z["leads"])
        base = pd.Timestamp(issue, tz="UTC")
        # 블록 중심 시각(UTC) = 발행 + lead - 1.5h
        centers = [base + pd.Timedelta(hours=float(l) - 1.5) for l in leads]
        rec = {"_c": centers}
        for var in ("DSWRF", "TCDC"):
            B = _blocks(z[var], leads)
            for k, v in _boxes(B, z["lat"], z["lon"]).items():
                rec[f"gfs_{var.lower()}_{k}"] = v
        df = pd.DataFrame(rec).set_index("_c")
        # 대상일 D의 시간(우측닫힘 ts) 중심 = ts - 0.5h. 블록 중심 사이 선형보간 (D 범위 안에서만)
        tgt_day = (issue + dt.timedelta(days=1)).date()
        ts = pd.date_range(f"{tgt_day} 01:00", periods=24, freq="h", tz=TZ)
        ctr = ts.tz_convert("UTC") - pd.Timedelta(minutes=30)
        x = df.index.astype("int64").to_numpy(); xq = ctr.astype("int64").to_numpy()
        out = pd.DataFrame({c: np.interp(xq, x, df[c].to_numpy(), left=np.nan, right=np.nan) for c in df.columns}, index=ts)
        rows.append(out)
    g = pd.concat(rows).astype("float32")
    g = g[~g.index.duplicated()]
    return g.reindex(index)


if __name__ == "__main__":
    g = load_gfs(pd.date_range("2021-06-01 01:00", "2026-06-01 00:00", freq="h", tz=TZ))
    print(g.shape, "결측 시각 비율(주간 9~16시):", round(g.gfs_dswrf_all[(g.index.hour >= 9) & (g.index.hour <= 16)].isna().mean(), 4))
    print("월별 영역평균 DSWRF(주간 9~16시):", (lambda x: x.groupby(x.index.month))(g.gfs_dswrf_all[(g.index.hour >= 9) & (g.index.hour <= 16)]).mean().round(0).to_dict())
