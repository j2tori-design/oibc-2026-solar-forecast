"""GFS 피처 세트 비교 (학습 2021-06~2024-05 / 검증 2024-06~2025-05, 층화구성).

    python src/validate_gfs25.py MODE [ET|L63 ...] [--cfg key=val ...]
    MODE: 1(0.5°3시간, v3) 2(0.25°1시간+보조) 3(둘 다)
"""
import sys, time, json, os, argparse
import numpy as np, pandas as pd, lightgbm as lgb
sys.path.insert(0, os.path.dirname(__file__))
import common
from common import *
ap = argparse.ArgumentParser(); ap.add_argument("mode", type=int); ap.add_argument("models", nargs="*", default=["ET", "L63"])
ap.add_argument("--cs", type=float, default=0.5); ap.add_argument("--n", type=int, default=0); ap.add_argument("--tag", default=""); ap.add_argument("--alpha", type=float, default=0)
a = ap.parse_args()
common.USE_GFS = a.mode
t0 = time.time(); log = lambda m: print(f"[{time.time()-t0:6.0f}s] {m}", flush=True)
TR0 = pd.Timestamp("2021-06-01 01:00", tz=TZ); VA0 = pd.Timestamp("2024-06-01 01:00", tz=TZ)
sites = load_sites(); gen = load_gen(); smp = load_train_smp(); gen = gen[gen.ts >= TR0]
d = build(sites, gen, "train"); d["cf"] = (d.energy / d.capacity_kw).clip(0, 1.1).astype("float32")
F = feat_cols(d)
log(f"rows {len(d):,} feats {len(F)}  주간 GFS 결측 {d.filter(like='dswrf_all').iloc[:, 0][d.elev > 10].isna().mean():.4f}")
tr = (d.ts < VA0).to_numpy(); va = ~tr
act = pd.read_parquet(f"{OUT}/val_act.parquet"); comp = pd.read_csv(f"{OUT}/composition.csv")
st = {g: [c for c in comp.site_id[comp.group == g] if c in act] for g in ("G1", "G2")}
key = pd.MultiIndex.from_frame(d.loc[va, ["ts", "site_id"]]); capv = d.capacity_kw[va].to_numpy()
cp = dict(**(dict(objective="huber", alpha=a.alpha) if a.alpha else {}), learning_rate=0.03, subsample=0.7, subsample_freq=1, verbose=-1, n_jobs=-1)
EXP = {"ET": ([f for f in F if f != "sid"], dict(num_leaves=31, min_child_samples=1000, colsample_bytree=a.cs, extra_trees=True, n_estimators=a.n or 1300)),
       "L63": (F, dict(num_leaves=63, min_child_samples=500, colsample_bytree=a.cs, reg_lambda=10, n_estimators=a.n or 1000))}
rf = f"{OUT}/val_gfs25.json"; res = json.load(open(rf)) if os.path.exists(rf) else {}
for mname in a.models:
    FF, cfg = EXP[mname]
    m = lgb.LGBMRegressor(**cp, **cfg).fit(d.loc[tr, FF], d.cf[tr], categorical_feature=["sid"] if "sid" in FF else "auto")
    p = np.clip(m.predict(d.loc[va, FF]), 0, None) * capv
    pw = pd.Series(p, index=key).unstack().reindex(index=act.index, columns=act.columns)
    name = f"{mname}_g{a.mode}{a.tag}"
    pw.to_parquet(f"{OUT}/val_pred_{name}.parquet")
    r = penalty(pw, act, st, smp); res[name] = r["total"] / 1e6
    imp = pd.Series(m.booster_.feature_importance("gain"), FF); imp /= imp.sum()
    log(f"{name:14s} {r['total']/1e6:.1f}M  상위: {imp.sort_values(ascending=False).head(6).round(3).to_dict()}")
    json.dump(res, open(rf, "w"), indent=1)
