"""설정 비교: 조기종료 없이 반복수별 검증 페널티 기록 (학습 2021-06~2024-05 / 검증 2024-06~2025-05)."""
import sys, time
import numpy as np, pandas as pd, lightgbm as lgb
sys.path.insert(0, __import__("os").path.dirname(__file__))
from common import *
t0=time.time(); log=lambda m:print(f"[{time.time()-t0:6.0f}s] {m}",flush=True)
TR0=pd.Timestamp("2021-06-01 01:00",tz=TZ); VA0=pd.Timestamp("2024-06-01 01:00",tz=TZ)
sites=load_sites(); gen=load_gen(); smp=load_train_smp(); gen=gen[gen.ts>=TR0]
d=build(sites,gen,"train"); d["cf"]=(d.energy/d.capacity_kw).clip(0,1.1).astype("float32")
F=feat_cols(d); tr=(d.ts<VA0).to_numpy(); va=~tr
log(f"rows {len(d):,} feats {len(F)}")
act=pd.read_parquet(f"{OUT}/val_act.parquet")
ref={"G1":[c for c in sites.site_id[sites.current_group=="A"] if c in act.columns],"G2":[c for c in sites.site_id[sites.current_group=="B"] if c in act.columns]}
key=pd.MultiIndex.from_frame(d.loc[va,["ts","site_id"]]); capv=d.capacity_kw[va].to_numpy()
CFG={
 "L127_m200":   dict(num_leaves=127,min_child_samples=200,colsample_bytree=0.6),
 "L31_m1000":   dict(num_leaves=31,min_child_samples=1000,colsample_bytree=0.5),
 "L63_m500_l2": dict(num_leaves=63,min_child_samples=500,colsample_bytree=0.5,reg_lambda=10),
 "L31_nosid":   dict(num_leaves=31,min_child_samples=1000,colsample_bytree=0.5,_nosid=True),
}
only=sys.argv[1:] or list(CFG)
for name in only:
    c=dict(CFG[name]); nosid=c.pop("_nosid",False); FF=[f for f in F if not(nosid and f=="sid")]
    m=lgb.LGBMRegressor(n_estimators=1200,learning_rate=0.03,subsample=0.7,subsample_freq=1,verbose=-1,n_jobs=-1,**c)
    m.fit(d.loc[tr,FF],d.cf[tr],categorical_feature=["sid"] if not nosid else "auto")
    out=[]
    for it in (100,200,300,500,800,1200):
        p=np.clip(m.predict(d.loc[va,FF],num_iteration=it),0,None)*capv
        pw=pd.Series(p,index=key).unstack().reindex(index=act.index,columns=act.columns)
        r=penalty(pw,act,ref,smp); out.append(f"{it}:{r['total']/1e6:.1f}")
        if it==1200 or it==300: pw.to_parquet(f"{OUT}/val_pred_{name}_{it}.parquet")
    log(f"{name:12s} total(M) by iters  "+"  ".join(out))
