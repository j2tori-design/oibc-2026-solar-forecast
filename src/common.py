"""OIBC 2026 공통 모듈: 데이터 로드, 피처 생성, 대회 점수식.

규정 준수 메모
- 입력은 대상일 전일 17:00 이전 발행 예보(round 10/17)와 sites.csv 메타, 태양 기하, 달력(요일·공휴일)만 쓴다.
- 평가 기간 실제 SMP는 입력/손실 가중치에 쓰지 않는다 (학습 기간 SMP만 학습 가중치로 사용 가능).
- 같은 날 예보 결손은 같은 대상시각의 다른 발행분(round 10)으로 채운다.
- 평가 기간 전체 통계(정규화 등)는 쓰지 않는다. 지역 평균은 '같은 발행분·같은 시각' 안의 관측소 평균이다.
"""
from __future__ import annotations
import os
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
OUT = os.path.join(ROOT, "out")
TZ = "Asia/Seoul"

TRAIN_IDX = pd.date_range("2021-01-01 01:00", "2025-06-01 00:00", freq="h", tz=TZ)
TEST_IDX = pd.date_range("2025-06-01 01:00", "2026-06-01 00:00", freq="h", tz=TZ)

WA17 = ["wa_cloud", "wa_temp", "wa_humidity", "wa_rain", "wa_snow", "wa_wind_speed", "wa_ground_press"]
WB17 = ["wb_cloud", "wb_temp", "wb_rel_hum", "wb_uv_idx", "wb_precip_prob", "wb_total_liq",
        "wb_vis", "wb_ceiling", "wb_dew_point", "wb_snow", "wb_wind_speed"]
WA10 = ["wa_cloud", "wa_humidity", "wa_rain"]
WB10 = ["wb_cloud", "wb_uv_idx", "wb_precip_prob", "wb_vis"]
REG_A = ["wa_cloud", "wa_humidity", "wa_rain"]
REG_B = ["wb_cloud", "wb_uv_idx", "wb_rel_hum", "wb_precip_prob", "wb_vis"]


def k_weight(idx: pd.DatetimeIndex) -> np.ndarray:
    """공개 규칙: ts 시가 11~15이면 3, 그 외 1."""
    return np.where(np.isin(idx.hour, [11, 12, 13, 14, 15]), 3.0, 1.0)


def load_sites() -> pd.DataFrame:
    s = pd.read_csv(os.path.join(DATA, "sites.csv"))
    s["sid"] = s.site_id.str[2:].astype(int)
    return s


def load_gen() -> pd.DataFrame:
    g = pd.read_parquet(os.path.join(DATA, "train", "generation.parquet"))
    g["ts"] = pd.to_datetime(g.ts)
    return g


def load_train_smp() -> pd.Series:
    m = pd.read_csv(os.path.join(DATA, "train", "smp.csv"))
    m["ts"] = pd.to_datetime(m.ts)
    return m.set_index("ts").smp


def load_forecast(part: str, prov: str) -> pd.DataFrame:
    """part: train|test, prov: wa|wb. round17을 기본으로, 결손 행은 같은 대상시각 round10 값으로 채운다."""
    d = pd.read_parquet(os.path.join(DATA, part, f"forecast_{prov}.parquet"))
    d["ts"] = pd.to_datetime(d.ts)
    st = f"{prov}_station"
    vals = [c for c in d.columns if c not in (st, "round", "ts")]
    d[vals] = d[vals].astype("float32")
    r17 = d[d["round"] == 17].drop(columns="round").set_index([st, "ts"])
    r10 = d[d["round"] == 10].drop(columns="round").set_index([st, "ts"])
    full = r17.combine_first(r10)          # r17 우선, 없으면 r10 (같은 날 다른 발행분)
    return full, r10


def solar(ts: pd.DatetimeIndex, lat: np.ndarray, lon: np.ndarray):
    """태양 고도·방위 (NOAA 근사). ts는 우측닫힘이므로 구간 중앙(-30분) 기준."""
    doy = ts.dayofyear.to_numpy()
    hour = ts.hour.to_numpy() + ts.minute.to_numpy() / 60.0
    g = 2 * np.pi / 365.0 * (doy - 1 + (hour - 12) / 24.0)
    eqtime = 229.18 * (0.000075 + 0.001868*np.cos(g) - 0.032077*np.sin(g)
                       - 0.014615*np.cos(2*g) - 0.040849*np.sin(2*g))
    decl = (0.006918 - 0.399912*np.cos(g) + 0.070257*np.sin(g)
            - 0.006758*np.cos(2*g) + 0.000907*np.sin(2*g)
            - 0.002697*np.cos(3*g) + 0.00148*np.sin(3*g))
    tst = (hour - 0.5) * 60 + eqtime + 4 * (lon - 135.0)
    ha = np.radians(tst / 4.0 - 180.0)
    la = np.radians(lat)
    cosz = np.clip(np.sin(la)*np.sin(decl) + np.cos(la)*np.cos(decl)*np.cos(ha), -1, 1)
    elev = 90.0 - np.degrees(np.arccos(cosz))
    az = np.degrees(np.arctan2(-np.sin(ha), np.tan(decl)*np.cos(la) - np.sin(la)*np.cos(ha))) % 360
    return elev.astype("float32"), az.astype("float32"), cosz.astype("float32")


def off_day(idx: pd.DatetimeIndex) -> np.ndarray:
    """주말 또는 공휴일(대체·임시공휴일, 선거일 포함) 여부. 공지상 사용 허용."""
    import holidays
    kr = holidays.KR(years=range(2021, 2027))
    d = idx - pd.Timedelta(hours=1)        # 우측닫힘: ts 00:00은 전날 23~24시
    dates = d.date
    hol = np.array([x in kr for x in dates])
    return (hol | (d.dayofweek >= 5)).astype("int8"), hol.astype("int8")


def station_features(prov: str, part: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """관측소×시각 피처(round17 + round10 일부 + 인접시각/일평균) 과 지역(전 관측소) 평균."""
    full, r10 = load_forecast(part, prov)
    st = f"{prov}_station"
    c17 = WA17 if prov == "wa" else WB17
    c10 = WA10 if prov == "wa" else WB10
    f = full[c17].copy()
    r10 = r10[c10].reindex(f.index)
    for c in c10:
        f[c + "_r10"] = r10[c]
        f[c + "_d1017"] = f[c] - r10[c]
    # 인접 시각 (같은 발행분 안의 값) 및 대상일 일평균
    f = f.reset_index().sort_values([st, "ts"])
    key = ["wa_cloud", "wa_humidity"] if prov == "wa" else ["wb_cloud", "wb_uv_idx", "wb_rel_hum", "wb_vis"]
    for c in key:
        grp = f.groupby(st)[c]
        f[c + "_prev"] = grp.shift(1)
        f[c + "_next"] = grp.shift(-1)
    if prov == "wb":   # UV는 정시 순간값 → 우측닫힘 1시간 구간 대표값은 (ts-1, ts) 평균
        f["wb_uv_mid"] = (f.wb_uv_idx + f.wb_uv_idx_prev) / 2
    # 대상일 주간(9~17시) 평균 — 같은 발행분 안의 값
    f["_day"] = (f.ts - pd.Timedelta(hours=1)).dt.normalize()
    dmask = f.ts.dt.hour.between(9, 17)
    for c in (["wa_cloud"] if prov == "wa" else ["wb_cloud", "wb_uv_idx"]):
        dm = f[dmask].groupby([st, "_day"])[c].mean().rename(c + "_daymean")
        f = f.join(dm, on=[st, "_day"])
    f = f.drop(columns="_day")
    reg_cols = REG_A if prov == "wa" else REG_B
    reg = full[reg_cols].groupby(level="ts").agg(["mean", "std"])
    reg.columns = [f"reg_{a}_{b}" for a, b in reg.columns]
    return f, reg.astype("float32")


def build(sites: pd.DataFrame, base: pd.DataFrame, part: str, cache: dict | None = None) -> pd.DataFrame:
    """base: (site_id, ts[, energy]) → 피처 행렬. 주간(elev>-3)만 반환."""
    if cache is None:
        cache = {}
    for prov in ("wa", "wb"):
        if (part, prov) not in cache:
            cache[(part, prov)] = station_features(prov, part)
    d = base.merge(sites[["site_id", "sid", "capacity_kw", "lat", "lon", "wa_station", "wb_station",
                          "wa_dist", "wb_dist"]], on="site_id", how="left")
    ts = pd.DatetimeIndex(d.ts)
    d["elev"], d["azim"], d["cosz"] = solar(ts, d.lat.to_numpy(), d.lon.to_numpy())
    d = d[d.elev > -3].reset_index(drop=True)
    for prov in ("wa", "wb"):
        f, reg = cache[(part, prov)]
        d = d.merge(f, on=[f"{prov}_station", "ts"], how="left")
        d = d.join(reg, on="ts")
    ts = pd.DatetimeIndex(d.ts)
    doy = ts.dayofyear.to_numpy()
    d["doy_sin"] = np.sin(2*np.pi*doy/365.25).astype("float32")
    d["doy_cos"] = np.cos(2*np.pi*doy/365.25).astype("float32")
    d["hour"] = ts.hour.to_numpy().astype("int8")
    d["toa"] = (np.clip(d.cosz, 0, None) * (1 + 0.033*np.cos(2*np.pi*doy/365))).astype("float32")
    d["off"], d["hol"] = off_day(ts)
    d["dow"] = (ts - pd.Timedelta(hours=1)).dayofweek.astype("int8")
    # 외부 소스(NOAA GFS) 공통 피처 — 모든 발전소에 같은 값. USE_GFS: 0 없음, 1 0.5°3시간, 2 0.25°1시간+보조, 3 1+2, 4 2+앙상블, 5 2+앙상블 요약, 6 전부(모델별로 열 부분집합 사용)
    tsu = pd.DatetimeIndex(sorted(d.ts.unique()))
    if USE_GFS in (1, 3, 6):
        from gfs_features import load_gfs
        if "gfs" not in cache:
            cache["gfs"] = load_gfs(tsu)
        d = d.join(cache["gfs"], on="ts")
    if USE_GFS in (2, 3, 4, 5, 6):
        from gfs25_features import load_gfs25
        if "gfs25" not in cache:
            cache["gfs25"] = load_gfs25(tsu)
        d = d.join(cache["gfs25"], on="ts")
    if USE_GFS in (4, 6):   # + GEFS 앙상블 평균·표준편차, GFS 직전 18Z
        from ens_features import load_ens
        if "ens" not in cache:
            cache["ens"] = load_ens(tsu)
        d = d.join(cache["ens"], on="ts")
    if USE_GFS == 5:   # + 앙상블 요약 6개만 (영역평균·불확실성·직전 실행 차이)
        from ens_features import load_ens
        if "ens" not in cache:
            cache["ens"] = load_ens(tsu)
        d = d.join(cache["ens"][ENS_SEL], on="ts")
    return d


USE_GFS = 0
ENS_SEL = ["e_avg_dswrf_all", "e_spr_dswrf_all", "e_dswrf_relspr", "e_g18_dswrf_all", "e_g18_minus_avg", "e_spr_tcdc_all"]


DROP = {"site_id", "ts", "energy", "wa_station", "wb_station", "cf", "w"}


def feat_set(F: list[str], kind: str) -> list[str]:
    """USE_GFS=6으로 만든 전체 열에서 피처 세트별 부분집합. g1: 0.5°3시간, g2: 0.25°1시간+보조, g4: g2+앙상블 전체, g5: g2+앙상블 요약."""
    base = [f for f in F if not f.startswith(("gfs_", "g_", "e_"))]
    g1 = [f for f in F if f.startswith("gfs_")]; g2 = [f for f in F if f.startswith("g_")]
    ens = [f for f in F if f.startswith("e_")]
    return {"g1": base + g1, "g2": base + g2, "g4": base + g2 + ens, "g5": base + g2 + [f for f in ENS_SEL if f in F]}[kind]


def feat_cols(d: pd.DataFrame) -> list[str]:
    return [c for c in d.columns if c not in DROP]


def penalty(pred: pd.DataFrame, act: pd.DataFrame, groups: dict, smp: pd.Series) -> dict:
    """대회식 페널티 Σ SMP·k·|Σ_i∈G (pred_i − act_i)|.
    pred/act: index=ts, columns=site_id (wide). act가 NaN인 칸은 양쪽 모두 제외(검증 전용)."""
    m = act.notna()
    e = (pred.where(m) - act).fillna(0)
    w = smp.reindex(act.index).fillna(0).to_numpy() * k_weight(act.index)
    out = {}
    for g, cols in groups.items():
        eg = e[cols].sum(1).to_numpy()
        out[g] = float((w * np.abs(eg)).sum())
        out[g + "_nmae"] = float(np.abs(eg).sum() / act[cols].sum(1).sum())
    out["total"] = sum(out[g] for g in groups)
    lb = float((w * np.abs(e.sum(1).to_numpy())).sum())
    out["one_pool_bound"] = lb
    return out
