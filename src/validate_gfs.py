"""GFS 피처 효과 검증 (학습 2021-06~2024-05 / 검증 2024-06~2025-05, 층화구성). v2 구성요소와 동일 설정."""
import sys, time
import numpy as np, pandas as pd, lightgbm as lgb
sys.path.insert(0, __import__("os").path.dirname(__file__))
import common
from common import *
common.USE_GFS = True
t0=time.time(); log=lambda m:print(f"[{time.time()-t0:6.0f}s] {m}",flush=True)
TR0=pd.Timestamp("2021-06-01 01:00",tz=TZ); VA0=pd.Timestamp("2024-06-01 01:00",tz=TZ)
sites=load_sites(); gen=load_gen(); smp=load_train_smp(); gen=gen[gen.ts>=TR0]
d=build(sites,gen,"train"); d["cf"]=(d.energy/d.capacity_kw).clip(0,1.1).astype("float32")
F=feat_cols(d); G=[f for f in F if f.startswith("gfs_")]
log(f"rows {len(d):,} feats {len(F)} (gfs {len(G)}), gfs 결측(주간) {d.gfs_dswrf_all[d.elev>10].isna().mean():.4f}")
tr=(d.ts<VA0).to_numpy(); va=~tr
act=pd.read_parquet(f"{OUT}/val_act.parquet"); comp=pd.read_csv(f"{OUT}/composition.csv")
st={g:[c for c in comp.site_id[comp.group==g] if c in act] for g in ("G1","G2")}
key=pd.MultiIndex.from_frame(d.loc[va,["ts","site_id"]]); capv=d.capacity_kw[va].to_numpy()
common_p=dict(learning_rate=0.03,subsample=0.7,subsample_freq=1,verbose=-1,n_jobs=-1)
EXP={"ET_nosid_gfs":([f for f in F if f!="sid"],dict(num_leaves=31,min_child_samples=1000,colsample_bytree=0.5,extra_trees=True,n_estimators=1300)),
     "L63_sid_gfs":(F,dict(num_leaves=63,min_child_samples=500,colsample_bytree=0.5,reg_lambda=10,n_estimators=1000))}
for name,(FF,cfg) in EXP.items():
    m=lgb.LGBMRegressor(**common_p,**cfg).fit(d.loc[tr,FF],d.cf[tr],categorical_feature=["sid"] if "sid" in FF else "auto")
    p=np.clip(m.predict(d.loc[va,FF]),0,None)*capv
    pw=pd.Series(p,index=key).unstack().reindex(index=act.index,columns=act.columns); pw.to_parquet(f"{OUT}/val_pred_{name}.parquet")
    r=penalty(pw,act,st,smp); log(f"{name:14s} {r['total']/1e6:.1f}M nMAE {r['G1_nmae']:.4f}/{r['G2_nmae']:.4f}")
    imp=pd.Series(m.booster_.feature_importance("gain"),FF); imp=imp/imp.sum()
    print(f"  GFS 피처 중요도 합 {imp[G].sum():.3f}; 상위:", imp.sort_values(ascending=False).head(8).round(3).to_dict())
a=pd.read_parquet(f"{OUT}/val_pred_L63_sid_gfs.parquet"); c=pd.read_parquet(f"{OUT}/val_pred_ET_nosid_gfs.parquet")
print("v2식 블렌드(L63 1: ET 2) + GFS:", round(penalty((a+2*c)/3,act,st,smp)['total']/1e6,1), "M  (v2 GFS 없음: 1875.4M)")
