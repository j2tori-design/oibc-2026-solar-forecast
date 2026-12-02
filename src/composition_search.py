"""그룹 구성 국소탐색 (학습 기간 검증 예측 오차만 사용). 과적합 점검: 홀수/짝수 날로 나눠 한쪽에서 탐색, 다른 쪽에서 평가.

    python src/composition_search.py ET_nosid_gfs L63_sid_gfs
"""
import sys
import numpy as np, pandas as pd
sys.path.insert(0, __import__("os").path.dirname(__file__))
from common import *
from composition import stratified, MIN_CAP

names = sys.argv[1:] or ["ET_nosid_gfs", "L63_sid_gfs"]
sites = load_sites(); cap = sites.capacity_kw.to_numpy(); ids = sites.site_id.to_numpy()
smp = load_train_smp(); act = pd.read_parquet(f"{OUT}/val_act.parquet")
ws = {"ET_nosid_gfs": 2, "L63_sid_gfs": 1}
pred = sum(ws.get(n, 1) * pd.read_parquet(f"{OUT}/val_pred_{n}.parquet") for n in names) / sum(ws.get(n, 1) for n in names)
E = (pred.where(act.notna()) - act).fillna(0).reindex(columns=ids, fill_value=0.0)
w = smp.reindex(E.index).fillna(0).to_numpy() * k_weight(E.index)
keep = np.abs(E.to_numpy()).sum(1) > 0
E = E.to_numpy()[keep]; w = w[keep]; day = pd.DatetimeIndex(np.array(act.index)[keep]).dayofyear.to_numpy()
tot = E.sum(1)


def cost(g1, m):
    e1 = E[m][:, g1].sum(1); return float((w[m] * (np.abs(e1) + np.abs(tot[m] - e1))).sum())


def search(g1, m, iters=400):
    g1 = g1.copy(); Em, wm, tm = E[m], w[m], tot[m]
    e1 = Em[:, g1].sum(1); cur = (wm * (np.abs(e1) + np.abs(tm - e1))).sum()
    for _ in range(iters):
        sgn = np.where(g1, -1.0, 1.0)                       # 뒤집으면 e1 += sgn*E_i
        ne1 = e1[:, None] + Em * sgn[None]
        c = (wm[:, None] * (np.abs(ne1) + np.abs(tm[:, None] - ne1))).sum(0)
        newcap = cap[g1].sum() + sgn * cap
        c[(newcap < MIN_CAP) | (cap.sum() - newcap < MIN_CAP)] = np.inf
        i = int(c.argmin())
        if c[i] >= cur - 1e-6:
            break
        g1[i] = ~g1[i]; e1 = ne1[:, i]; cur = c[i]
    return g1


allm = np.ones(len(E), bool); odd = day % 2 == 1
lb = float((w * np.abs(tot)).sum())
g0 = stratified(sites, 8, 0)
print(f"블렌드 {names}  1그룹 하한 {lb/1e6:.1f}M  현재 층화구성 {cost(g0, allm)/1e6:.1f}M (+{cost(g0, allm)/lb-1:.2%})")
for tr, te, lab in ((odd, ~odd, "홀수→짝수"), (~odd, odd, "짝수→홀수")):
    lbt = float((w[te] * np.abs(tot[te])).sum())
    g = search(g0, tr)
    print(f"{lab}: 평가쪽 하한 대비 층화 +{cost(g0, te)/lbt-1:.2%} → 탐색 +{cost(g, te)/lbt-1:.2%} (탐색쪽 +{cost(g, tr)/float((w[tr]*np.abs(tot[tr])).sum())-1:.2%}), 바뀐 발전소 {(g != g0).sum()}")
