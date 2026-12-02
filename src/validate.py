"""시간분할 검증: 학습 2021-06 ~ 2024-05, 검증 2024-06 ~ 2025-05 (평가 구간과 같은 계절 순서).
발전소별 모델 → 그룹 합산 → 대회식 페널티. 집계값만 출력한다.

    python src/validate.py
"""
import sys, time, json
import numpy as np, pandas as pd, lightgbm as lgb
sys.path.insert(0, __import__("os").path.dirname(__file__))
from common import *

t0 = time.time(); log = lambda m: print(f"[{time.time()-t0:6.0f}s] {m}", flush=True)
TR0 = pd.Timestamp("2021-06-01 01:00", tz=TZ)
VA0 = pd.Timestamp("2024-06-01 01:00", tz=TZ)

sites = load_sites(); gen = load_gen(); smp = load_train_smp()
gen = gen[gen.ts >= TR0]
d = build(sites, gen, "train")
d["cf"] = (d.energy / d.capacity_kw).clip(0, 1.1).astype("float32")
d["w"] = k_weight(pd.DatetimeIndex(d.ts))
F = feat_cols(d)
log(f"rows {len(d):,} feats {len(F)}")
tr = (d.ts < VA0).to_numpy(); va = ~tr

BASE_F = ["wa_cloud", "wa_temp", "wa_humidity", "wa_rain", "wa_wind_speed", "wa_ground_press",
          "wb_cloud", "wb_temp", "wb_rel_hum", "wb_uv_idx", "wb_precip_prob", "wb_total_liq", "wb_vis",
          "wb_wind_speed", "wb_dew_point", "elev", "azim", "cosz", "doy_sin", "doy_cos", "hour",
          "capacity_kw", "lat", "lon"]
P = dict(n_estimators=1500, learning_rate=0.04, num_leaves=127, min_child_samples=200, subsample=0.8,
         subsample_freq=1, colsample_bytree=0.6, reg_lambda=1.0, verbose=-1, n_jobs=-1)
VARIANTS = {
    "base_l2":      dict(feats=BASE_F, obj="l2", w=False),
    "full_l2":      dict(feats=F, obj="l2", w=False),
    "full_l2_k":    dict(feats=F, obj="l2", w=True),
    "full_l1_k":    dict(feats=F, obj="l1", w=True),
}
only = sys.argv[1:] or list(VARIANTS)
act = d[va].pivot(index="ts", columns="site_id", values="energy")
ref = {"G1": sites.site_id[sites.current_group == "A"].tolist(),
       "G2": sites.site_id[sites.current_group == "B"].tolist()}
ref = {g: [c for c in v if c in act.columns] for g, v in ref.items()}
res = {}
for name in only:
    v = VARIANTS[name]
    cat = ["sid"] if "sid" in v["feats"] else "auto"
    # 조기종료용 내부 검증: 학습 구간 마지막 3개월 (검증 구간은 건드리지 않음)
    es = (d.ts >= pd.Timestamp("2024-03-01 01:00", tz=TZ)).to_numpy() & tr
    m = lgb.LGBMRegressor(objective=v["obj"], **P)
    m.fit(d.loc[tr & ~es, v["feats"]], d.cf[tr & ~es], sample_weight=d.w[tr & ~es] if v["w"] else None,
          eval_set=[(d.loc[es, v["feats"]], d.cf[es])], eval_metric="l1",
          callbacks=[lgb.early_stopping(100, verbose=False)], categorical_feature=cat)
    best = m.best_iteration_
    p = np.clip(m.predict(d.loc[va, v["feats"]], num_iteration=best), 0, None) * d.capacity_kw[va]
    pw = pd.Series(p.to_numpy(), index=pd.MultiIndex.from_frame(d.loc[va, ["ts", "site_id"]])).unstack()
    pw = pw.reindex(index=act.index, columns=act.columns)
    r = penalty(pw, act, ref, smp); r["best_iter"] = best
    res[name] = r
    log(f"{name:12s} best_it={best} G1={r['G1']/1e6:.1f}M G2={r['G2']/1e6:.1f}M total={r['total']/1e6:.1f}M "
        f"nMAE G1={r['G1_nmae']:.4f} G2={r['G2_nmae']:.4f} | 1그룹하한={r['one_pool_bound']/1e6:.1f}M")
    pw.to_parquet(f"{OUT}/val_pred_{name}.parquet")
    if name == "full_l2_k":
        imp = pd.Series(m.booster_.feature_importance("gain"), v["feats"]).sort_values(ascending=False)
        print((imp / imp.sum()).round(3).head(25).to_string())
act.to_parquet(f"{OUT}/val_act.parquet")
json.dump(res, open(f"{OUT}/val_results.json", "a"), ensure_ascii=False); print()
