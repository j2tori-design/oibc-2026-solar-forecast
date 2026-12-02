"""그룹 직접 모델: 고정 구성(composition.csv)의 그룹 설비이용률을 전 관측소 예보(넓은 열)로 직접 예측.

합성 이력: 각 시각 그룹 CF = Σ(가용 발전소 발전량) / Σ(가용 발전소 용량). 가용 용량이 그룹 용량의 25% 미만인 시각은 제외.
두 그룹을 한 모델에 쌓아 학습(group 지시변수). 예보는 전 관측소 값을 모든 그룹에 같은 열로 넣는다.

    python src/group_model.py val    # 학습 2021-06~2024-05 → 검증 2024-06~2025-05, 사이트합 모델과 블렌드 비교
    python src/group_model.py test   # 전체 학습 → 평가 구간 그룹 예측 저장
"""
import sys, time
import numpy as np, pandas as pd, lightgbm as lgb
sys.path.insert(0, __import__("os").path.dirname(__file__))
from common import *

t0 = time.time(); log = lambda m: print(f"[{time.time()-t0:6.0f}s] {m}", flush=True)
MODE = sys.argv[1] if len(sys.argv) > 1 else "val"
TR0 = pd.Timestamp("2021-06-01 01:00", tz=TZ); VA0 = pd.Timestamp("2024-06-01 01:00", tz=TZ)
WA_W = ["wa_cloud", "wa_humidity", "wa_rain"]
WB_W = ["wb_cloud", "wb_uv_idx", "wb_rel_hum", "wb_precip_prob", "wb_vis"]


def wide(part: str, idx: pd.DatetimeIndex) -> pd.DataFrame:
    cols = []
    for prov, vs in (("wa", WA_W), ("wb", WB_W)):
        full, r10 = load_forecast(part, prov)
        st = f"{prov}_station"
        x = full[vs].reset_index().pivot(index="ts", columns=st, values=vs)
        x.columns = [f"{a}_{b}" for a, b in x.columns]
        x = x.reindex(idx)
        cols.append(x)
        if prov == "wb":   # UV 구간 대표값 (ts-1, ts 평균) — 같은 발행분 안
            uv = x[[c for c in x.columns if c.startswith("wb_uv_idx_")]]
            mid = (uv + uv.shift(1)) / 2
            mid.columns = [c.replace("wb_uv_idx_", "wb_uvmid_") for c in uv.columns]
            cols.append(mid)
        key = "wa_cloud" if prov == "wa" else "wb_cloud"
        r = r10[[key]].reset_index().pivot(index="ts", columns=st, values=key).reindex(idx)
        r.columns = [f"{key}_r10_{c}" for c in r.columns]
        cols.append(r)
        m = full[vs].groupby(level="ts").mean().reindex(idx); m.columns = [f"reg_{c}" for c in m.columns]
        cols.append(m)
    X = pd.concat(cols, axis=1).astype("float32")
    return X


def calendar(idx, lat, lon):
    e, a, c = solar(idx, np.full(len(idx), lat), np.full(len(idx), lon))
    doy = idx.dayofyear.to_numpy()
    off, hol = off_day(idx)
    return pd.DataFrame({"elev": e, "azim": a, "cosz": c, "toa": np.clip(c, 0, None) * (1 + 0.033*np.cos(2*np.pi*doy/365)),
                         "doy_sin": np.sin(2*np.pi*doy/365.25), "doy_cos": np.cos(2*np.pi*doy/365.25),
                         "hour": idx.hour, "off": off}, index=idx)


def group_target(sites, comp, idx):
    g = load_gen(); A = g.pivot(index="ts", columns="site_id", values="energy").reindex(idx)
    cap = sites.set_index("site_id").capacity_kw
    out = {}
    for G in ("G1", "G2"):
        cols = comp.site_id[comp.group == G]
        a = A.reindex(columns=cols)
        avail = a.notna().mul(cap[cols]).sum(1)
        cf = a.sum(1) / avail.replace(0, np.nan)
        out[G] = pd.DataFrame({"cf": cf, "avail": avail, "share": avail / cap[cols].sum()})
    return out, A


P = dict(objective="l2", learning_rate=0.02, num_leaves=15, min_child_samples=60, subsample=0.7, subsample_freq=1,
         colsample_bytree=0.2, reg_lambda=5, verbose=-1, n_jobs=-1)


def make_xy(sites, comp, idx, part, tgt=None):
    X = wide(part, idx)
    cal = calendar(idx, sites.lat.mean(), sites.lon.mean())
    rows = []
    for gi, G in enumerate(("G1", "G2")):
        Xi = pd.concat([X, cal], axis=1); Xi["grp"] = gi
        if tgt is not None:
            Xi["cf"] = tgt[G].cf.to_numpy(); Xi["share"] = tgt[G].share.to_numpy()
        Xi["G"] = G
        rows.append(Xi[cal.elev.to_numpy() > -3])
    return pd.concat(rows)


if __name__ == "__main__":
    sites = load_sites(); comp = pd.read_csv(f"{OUT}/composition.csv")
    if MODE == "val":
        idx = TRAIN_IDX[TRAIN_IDX >= TR0]
        tgt, A = group_target(sites, comp, idx)
        D = make_xy(sites, comp, idx, "train", tgt)
        FE = [c for c in D.columns if c not in ("cf", "share", "G")]
        log(f"그룹 행 {len(D):,}, 피처 {len(FE)}")
        tr = (D.index < VA0) & (D.share >= 0.25) & D.cf.notna()
        va = D.index >= VA0
        m = lgb.LGBMRegressor(n_estimators=4000, **P).fit(D.loc[tr, FE], D.cf[tr])
        smp = load_train_smp()
        act = pd.read_parquet(f"{OUT}/val_act.parquet")
        sp = (pd.read_parquet(f"{OUT}/val_pred_L63_m500_l2_1200.parquet") + pd.read_parquet(f"{OUT}/val_pred_L31_nosid_1200.parquet")) / 2
        capS = sites.set_index("site_id").capacity_kw
        mask = act.notna()
        w = smp.reindex(act.index).fillna(0).to_numpy() * k_weight(act.index)
        for it in (500, 1000, 2000, 3000, 4000):
            tot = {}
            gp_all = {}
            for G in ("G1", "G2"):
                cols = [c for c in comp.site_id[comp.group == G] if c in act.columns]
                sel = va & (D.G == G).to_numpy()
                gcf = pd.Series(np.clip(m.predict(D.loc[sel, FE], num_iteration=it), 0, None), index=D.index[sel]).reindex(act.index).fillna(0)
                availcap = mask[cols].mul(capS[cols]).sum(1)
                gp = gcf * availcap                                 # 가용 발전소 기준 그룹 예측
                spg = sp[cols].where(mask[cols]).sum(1)             # 사이트합 예측 (가용 기준)
                ag = act[cols].sum(1)
                for wt in (0.0, 0.3, 0.5, 0.7, 1.0):
                    p = wt * gp + (1 - wt) * spg
                    tot[wt] = tot.get(wt, 0) + float((w * np.abs(p - ag).to_numpy()).sum())
            log(f"iters {it:5d} | 그룹모델 비중별 총 페널티(M): " + "  ".join(f"{k}:{v/1e6:.1f}" for k, v in tot.items()))
        imp = pd.Series(m.booster_.feature_importance("gain"), FE).sort_values(ascending=False)
        print((imp / imp.sum()).round(3).head(15).to_string())
    else:
        it = int(sys.argv[2]) if len(sys.argv) > 2 else 2000
        idx = TRAIN_IDX[TRAIN_IDX >= TR0]
        tgt, _ = group_target(sites, comp, idx)
        D = make_xy(sites, comp, idx, "train", tgt)
        FE = [c for c in D.columns if c not in ("cf", "share", "G")]
        tr = (D.share >= 0.25) & D.cf.notna()
        T = make_xy(sites, comp, TEST_IDX, "test")
        capS = sites.set_index("site_id").capacity_kw
        pred = np.zeros(len(T))
        for s in range(3):
            m = lgb.LGBMRegressor(n_estimators=int(it * 1.1), random_state=s, **P).fit(D.loc[tr, FE], D.cf[tr])
            pred += np.clip(m.predict(T[FE]), 0, None) / 3
            log(f"seed {s} 완료")
        out = {}
        for G in ("G1", "G2"):
            sel = (T.G == G).to_numpy()
            out[G] = pd.Series(pred[sel], index=T.index[sel]).reindex(TEST_IDX).fillna(0) * capS[comp.site_id[comp.group == G]].sum()
        pd.DataFrame(out).to_parquet(f"{OUT}/test_group_pred.parquet")
        log("저장 test_group_pred.parquet")
