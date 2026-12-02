"""청천 상한(envelope) 실험: 발전소별 (월,시) cf 95분위(학습 구간만) → 피처 / 비율 타깃."""
import sys, time
import numpy as np, pandas as pd, lightgbm as lgb
sys.path.insert(0, __import__("os").path.dirname(__file__))
from common import *
t0=time.time(); log=lambda m:print(f"[{time.time()-t0:6.0f}s] {m}",flush=True)
TR0=pd.Timestamp("2021-06-01 01:00",tz=TZ); VA0=pd.Timestamp("2024-06-01 01:00",tz=TZ)


def envelope(d, until):
    """발전소별 (월, 시) cf 0.95분위. 표본<20이면 전체 발전소 같은 (월,시) 값으로 대체."""
    h = d[d.ts < until]
    ts = pd.DatetimeIndex(h.ts)
    key = pd.DataFrame({"site_id": h.site_id.values, "m": ts.month, "h": ts.hour, "cf": h.cf.values})
    q = key.groupby(["site_id", "m", "h"]).cf.agg(["quantile", "size"]) if False else \
        key.groupby(["site_id", "m", "h"]).cf.agg(q95=lambda x: x.quantile(0.95), n="size")
    fleet = key.groupby(["m", "h"]).cf.quantile(0.95).rename("fq")
    return q, fleet


def attach(d, q, fleet):
    ts = pd.DatetimeIndex(d.ts)
    k = pd.DataFrame({"site_id": d.site_id.values, "m": ts.month, "h": ts.hour})
    e = k.join(q, on=["site_id", "m", "h"]).join(fleet, on=["m", "h"])
    env = np.where((e.n >= 20).to_numpy(), e.q95.to_numpy(), e.fq.to_numpy())
    return np.nan_to_num(env, nan=0.0).astype("float32")


if __name__ == "__main__":
    sites=load_sites(); gen=load_gen(); smp=load_train_smp(); gen=gen[gen.ts>=TR0]
    d=build(sites,gen,"train"); d["cf"]=(d.energy/d.capacity_kw).clip(0,1.1).astype("float32")
    q,fleet=envelope(d,VA0); d["env"]=attach(d,q,fleet)
    F=feat_cols(d); tr=(d.ts<VA0).to_numpy(); va=~tr
    act=pd.read_parquet(f"{OUT}/val_act.parquet"); comp=pd.read_csv(f"{OUT}/composition.csv")
    st={g:[c for c in comp.site_id[comp.group==g] if c in act] for g in ("G1","G2")}
    key=pd.MultiIndex.from_frame(d.loc[va,["ts","site_id"]]); capv=d.capacity_kw[va].to_numpy(); envv=d.env[va].to_numpy()
    FN=[f for f in F if f!="sid"]
    cfg=dict(num_leaves=31,min_child_samples=1000,colsample_bytree=0.5,learning_rate=0.03,subsample=0.7,subsample_freq=1,verbose=-1,n_jobs=-1)
    base=pd.read_parquet(f"{OUT}/val_pred_L31_nosid_1200.parquet")
    print("기준 L31_nosid(env 없음):", round(penalty(base,act,st,smp)['total']/1e6,1))
    for name in ("env_feat","env_ratio"):
        if name=="env_feat":
            m=lgb.LGBMRegressor(n_estimators=1200,**cfg).fit(d.loc[tr,FN],d.cf[tr]); mult=np.ones(len(envv))
        else:
            ok=tr&(d.env.to_numpy()>0.02)
            y=(d.cf/d.env).clip(0,1.5)[ok]
            m=lgb.LGBMRegressor(n_estimators=1200,**cfg).fit(d.loc[ok,FN],y,sample_weight=d.env[ok]**2); mult=envv
        out=[]
        for it in (500,800,1200):
            p=np.clip(m.predict(d.loc[va,FN],num_iteration=it),0,None)*mult
            if name=="env_ratio": p=np.where(envv>0.02,p,0)
            pw=pd.Series(p*capv,index=key).unstack().reindex(index=act.index,columns=act.columns)
            out.append(f"{it}:{penalty(pw,act,st,smp)['total']/1e6:.1f}")
            if it==1200: pw.to_parquet(f"{OUT}/val_pred_{name}.parquet")
        log(f"{name:10s} 층화구성 총페널티(M) "+"  ".join(out))
