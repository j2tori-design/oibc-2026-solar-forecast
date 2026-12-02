"""전체 학습 구간으로 재학습 → 평가 구간 발전소별 예측 → composition.csv 기준 그룹 합산 → forecast.csv.

    python src/predict.py --obj l2 --weight k --iters 900 --seeds 3

평가 기간 입력: test 예보(전일 10·17시 발행) + sites 메타 + 태양기하 + 달력. 평가 기간 SMP 미사용.
"""
import sys, time, argparse
import numpy as np, pandas as pd, lightgbm as lgb
sys.path.insert(0, __import__("os").path.dirname(__file__))
import common
from common import *

ap = argparse.ArgumentParser()
ap.add_argument("--obj", default="l2"); ap.add_argument("--weight", default="k")
ap.add_argument("--iters", type=int, default=900); ap.add_argument("--seeds", type=int, default=3)
ap.add_argument("--tag", default="v1")
a = ap.parse_args()
t0 = time.time(); log = lambda m: print(f"[{time.time()-t0:6.0f}s] {m}", flush=True)
TR0 = pd.Timestamp("2021-06-01 01:00", tz=TZ)
common.USE_GFS = {"v3": 1, "v4": 2, "v5": 6}.get(a.tag, 0)   # 외부 소스 NOAA GFS 공통 피처 (v3: 0.5°3시간, v4: 0.25°1시간+보조)

sites = load_sites(); gen = load_gen(); gen = gen[gen.ts >= TR0]
d = build(sites, gen, "train")
d["cf"] = (d.energy / d.capacity_kw).clip(0, 1.1).astype("float32")
w = k_weight(pd.DatetimeIndex(d.ts)) if a.weight == "k" else None
F = feat_cols(d)
log(f"학습 {len(d):,}행 피처 {len(F)}")
grid = pd.MultiIndex.from_product([sites.site_id, TEST_IDX], names=["site_id", "ts"]).to_frame(index=False)
te = build(sites, grid, "test")
assert list(feat_cols(te)) == F
# v1: 검증(2024-06~2025-05)으로 고른 두 설정의 평균. 반복수는 학습량 증가(+1년)를 감안해 소폭 늘림.
CFGS = {
    "v1": [  # 검증 1,906M
        ("L63_sid",   dict(num_leaves=63, min_child_samples=500, colsample_bytree=0.5, reg_lambda=10, n_estimators=1000), F, a.seeds),
        ("L31_nosid", dict(num_leaves=31, min_child_samples=1000, colsample_bytree=0.5, n_estimators=1300), [f for f in F if f != "sid"], a.seeds),
    ],
    "v2": [  # 검증 1,875M: L63_sid 1 : extra-trees(nosid) 2
        ("L63_sid",   dict(num_leaves=63, min_child_samples=500, colsample_bytree=0.5, reg_lambda=10, n_estimators=1000), F, 1),
        ("ET_nosid",  dict(num_leaves=31, min_child_samples=1000, colsample_bytree=0.5, extra_trees=True, n_estimators=1300), [f for f in F if f != "sid"], 2),
    ],
}
CFGS["v3"] = CFGS["v2"]   # 검증 1,777M: v2와 같은 설정 + GFS 피처
_ET = dict(num_leaves=31, min_child_samples=1000, colsample_bytree=0.5, extra_trees=True, n_estimators=1300)
CFGS["v4"] = [  # 검증 1,742M: Huber 손실 ET 3종(alpha 0.15/0.30/0.45) + Huber L63, 같은 비중
    ("ET_h15", dict(_ET, objective="huber", alpha=0.15), [f for f in F if f != "sid"], 1),
    ("ET_h30", dict(_ET, objective="huber", alpha=0.30), [f for f in F if f != "sid"], 1),
    ("ET_h45", dict(_ET, objective="huber", alpha=0.45), [f for f in F if f != "sid"], 1),
    ("L63_h30", dict(num_leaves=63, min_child_samples=500, colsample_bytree=0.5, reg_lambda=10, n_estimators=1000,
                     objective="huber", alpha=0.30), F, 1),
]
if a.tag == "v5":   # 피처 세트 3종(g1/g2/g5) × Huber 모델 — 검증으로 고른 동일 비중 앙상블
    _L63 = dict(num_leaves=63, min_child_samples=500, colsample_bytree=0.5, reg_lambda=10, n_estimators=1000)
    nos = lambda k: [f for f in feat_set(F, k) if f != "sid"]
    hub = lambda c, al: dict(c, objective="huber", alpha=al)
    CFGS["v5"] = [  # 검증 1,719M
        ("g5_ET_h15", hub(_ET, 0.15), nos("g5"), 1), ("g5_ET_h30", hub(_ET, 0.30), nos("g5"), 1),
        ("g5_ET_h45", hub(_ET, 0.45), nos("g5"), 1), ("g5_L63_h30", hub(_L63, 0.30), feat_set(F, "g5"), 1),
        ("g1_ET_h15", hub(_ET, 0.15), nos("g1"), 1), ("g1_ET_h30", hub(_ET, 0.30), nos("g1"), 1),
        ("g1_ET_h45", hub(_ET, 0.45), nos("g1"), 1),
    ]
CFGS = CFGS[a.tag]
pred = np.zeros(len(te)); n = 0
for name, cfg, FF, nseed in CFGS:
    for s in range(nseed):
        m = lgb.LGBMRegressor(**{"objective": a.obj, **cfg}, learning_rate=0.03, subsample=0.7, subsample_freq=1, random_state=s,
                              verbose=-1, n_jobs=-1)
        m.fit(d[FF], d.cf, sample_weight=w, categorical_feature=["sid"] if "sid" in FF else "auto")
        pred += np.clip(m.predict(te[FF]), 0, None); n += 1
        log(f"{name} seed {s} 완료")
pred /= n
te["kwh"] = pred * te.capacity_kw
site = te.pivot(index="ts", columns="site_id", values="kwh").reindex(index=TEST_IDX, columns=sites.site_id).fillna(0.0)
site.to_parquet(f"{OUT}/test_site_pred_{a.tag}.parquet")
comp = pd.read_csv(f"{OUT}/composition.csv")
rows = []
for g in ("G1", "G2"):
    cols = comp.site_id[comp.group == g]
    rows.append(pd.DataFrame({"group": g, "ts": TEST_IDX, "forecast_kwh": site[cols].sum(1).to_numpy()}))
f = pd.concat(rows, ignore_index=True)
f["ts"] = f.ts.dt.strftime("%Y-%m-%d %H:%M:%S%z").str.replace(r"(\+\d{2})(\d{2})$", r"\1:\2", regex=True)
f["forecast_kwh"] = f.forecast_kwh.round(3)
f.to_csv(f"{OUT}/forecast_{a.tag}.csv", index=False)
log(f"저장 forecast_{a.tag}.csv {len(f)}행, G1 연간 {f[f.group=='G1'].forecast_kwh.sum()/1e6:.2f}GWh, G2 {f[f.group=='G2'].forecast_kwh.sum()/1e6:.2f}GWh")
