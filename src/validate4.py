"""발전소 고유 피처 축소·extra_trees 실험 (학습 ~2024-05 / 검증 2024-06~2025-05, 층화구성)."""
import sys, time
import numpy as np, pandas as pd, lightgbm as lgb
sys.path.insert(0, __import__("os").path.dirname(__file__))
from common import *
t0=time.time(); log=lambda m:print(f"[{time.time()-t0:6.0f}s] {m}",flush=True)
TR0=pd.Timestamp("2021-06-01 01:00",tz=TZ); VA0=pd.Timestamp("2024-06-01 01:00",tz=TZ)
sites=load_sites(); gen=load_gen(); smp=load_train_smp(); gen=gen[gen.ts>=TR0]
d=build(sites,gen,"train"); d["cf"]=(d.energy/d.capacity_kw).clip(0,1.1).astype("float32")
F=feat_cols(d); tr=(d.ts<VA0).to_numpy(); va=~tr
act=pd.read_parquet(f"{OUT}/val_act.parquet"); comp=pd.read_csv(f"{OUT}/composition.csv")
st={g:[c for c in comp.site_id[comp.group==g] if c in act] for g in ("G1","G2")}
key=pd.MultiIndex.from_frame(d.loc[va,["ts","site_id"]]); capv=d.capacity_kw[va].to_numpy()
base=dict(num_leaves=31,min_child_samples=1000,colsample_bytree=0.5,learning_rate=0.03,subsample=0.7,subsample_freq=1,verbose=-1,n_jobs=-1)
SITE=["sid","wa_dist","wb_dist","capacity_kw"]
EXP={"nosite_keeplatlon":([f for f in F if f not in SITE],{}),
     "nosite_nolatlon":([f for f in F if f not in SITE+["lat","lon"]],{}),
     "nosid_extratrees":([f for f in F if f!="sid"],{"extra_trees":True})}
for name,(FF,extra) in EXP.items():
    m=lgb.LGBMRegressor(n_estimators=1600,**base,**extra).fit(d.loc[tr,FF],d.cf[tr])
    out=[]
    for it in (800,1200,1600):
        p=np.clip(m.predict(d.loc[va,FF],num_iteration=it),0,None)*capv
        pw=pd.Series(p,index=key).unstack().reindex(index=act.index,columns=act.columns)
        out.append(f"{it}:{penalty(pw,act,st,smp)['total']/1e6:.1f}")
        if it==1200: pw.to_parquet(f"{OUT}/val_pred_{name}.parquet")
    log(f"{name:22s} "+"  ".join(out))
