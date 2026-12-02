"""GFS 피처 포함 상태에서 하이퍼파라미터 점검 (학습 2021-06~2024-05 / 검증 2024-06~2025-05, 층화구성).

    python src/validate_tune.py [실험이름 ...]
"""
import sys, time, json, os
import numpy as np, pandas as pd, lightgbm as lgb
sys.path.insert(0, os.path.dirname(__file__))
import common
from common import *
common.USE_GFS = True
t0 = time.time(); log = lambda m: print(f"[{time.time()-t0:6.0f}s] {m}", flush=True)
TR0 = pd.Timestamp("2021-06-01 01:00", tz=TZ); VA0 = pd.Timestamp("2024-06-01 01:00", tz=TZ)
sites = load_sites(); gen = load_gen(); smp = load_train_smp(); gen = gen[gen.ts >= TR0]
d = build(sites, gen, "train"); d["cf"] = (d.energy / d.capacity_kw).clip(0, 1.1).astype("float32")
F = feat_cols(d); NS = [f for f in F if f != "sid"]
tr = (d.ts < VA0).to_numpy(); va = ~tr
act = pd.read_parquet(f"{OUT}/val_act.parquet"); comp = pd.read_csv(f"{OUT}/composition.csv")
st = {g: [c for c in comp.site_id[comp.group == g] if c in act] for g in ("G1", "G2")}
key = pd.MultiIndex.from_frame(d.loc[va, ["ts", "site_id"]]); capv = d.capacity_kw[va].to_numpy()
wsmp = smp.reindex(pd.DatetimeIndex(d.ts[tr])).fillna(smp.mean()).clip(lower=1).to_numpy()
base = dict(learning_rate=0.03, subsample=0.7, subsample_freq=1, verbose=-1, n_jobs=-1,
            num_leaves=31, min_child_samples=1000, colsample_bytree=0.5, extra_trees=True, n_estimators=1300)
EXP = {
    "ET_cs03":   (NS, dict(colsample_bytree=0.3), None),
    "ET_cs07":   (NS, dict(colsample_bytree=0.7), None),
    "ET_n2500":  (NS, dict(n_estimators=2500), None),
    "ET_L63":    (NS, dict(num_leaves=63, n_estimators=1300), None),
    "ET_mcs300": (NS, dict(min_child_samples=300), None),
    "ET_smpw":   (NS, dict(), "smp"),
    "ET_huber":  (NS, dict(objective="huber", alpha=0.15), None),
    "ET_hub05":  (NS, dict(objective="huber", alpha=0.05), None),
    "ET_hub30":  (NS, dict(objective="huber", alpha=0.30), None),
    "ET_hub45":  (NS, dict(objective="huber", alpha=0.45), None),
    "ET_hub70":  (NS, dict(objective="huber", alpha=0.70), None),
    "L63_hub30": (F, dict(objective="huber", alpha=0.30, extra_trees=False, num_leaves=63, min_child_samples=500, reg_lambda=10, n_estimators=1000), None),
    "ET_hub_smpw": (NS, dict(objective="huber", alpha=0.15), "smp"),
    "L63_hub":   (F, dict(objective="huber", alpha=0.15, extra_trees=False, num_leaves=63, min_child_samples=500, reg_lambda=10, n_estimators=1000), None),
}
sel = sys.argv[1:] or list(EXP)
res = {}
rf = f"{OUT}/val_tune.json"
if os.path.exists(rf):
    res = json.load(open(rf))
for name in sel:
    FF, cfg, wt = EXP[name]
    m = lgb.LGBMRegressor(**{**base, **cfg}).fit(d.loc[tr, FF], d.cf[tr], sample_weight=wsmp if wt == "smp" else None,
                                              categorical_feature=["sid"] if "sid" in FF else "auto")
    p = np.clip(m.predict(d.loc[va, FF]), 0, None) * capv
    pw = pd.Series(p, index=key).unstack().reindex(index=act.index, columns=act.columns)
    pw.to_parquet(f"{OUT}/val_pred_{name}.parquet")
    r = penalty(pw, act, st, smp); res[name] = r["total"] / 1e6
    log(f"{name:12s} {r['total']/1e6:.1f}M  (ET 기준 1786.7M)")
    json.dump(res, open(rf, "w"), indent=1)
