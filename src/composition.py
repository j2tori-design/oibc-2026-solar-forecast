"""그룹 구성: 학습 데이터만으로 결정 (평가 기간 예보 통계 미사용).

원리: 페널티 |e1|+|e2| ≥ |e1+e2| 이므로, 두 그룹 오차가 같은 방향일수록(= 각 그룹이 전체의 축소판) 좋다.
→ 위경도 권역(공지 7항: 좌표로 이웃·그룹 정하기 허용)별로 용량을 반씩 나누는 층화 배정.
검증 구간(2024-06~2025-05, 학습 데이터) 예측 오차로 참조 구성·랜덤·지역분할과 비교한다.

    python src/composition.py [val_pred_name]
"""
import sys
import numpy as np, pandas as pd
sys.path.insert(0, __import__("os").path.dirname(__file__))
from common import *

MIN_CAP = 20000.0


def kmeans(xy, k, seed=0, it=100):
    rng = np.random.default_rng(seed)
    c = xy[rng.choice(len(xy), k, replace=False)]
    for _ in range(it):
        lab = ((xy[:, None] - c[None]) ** 2).sum(-1).argmin(1)
        c2 = np.array([xy[lab == j].mean(0) if (lab == j).any() else c[j] for j in range(k)])
        if np.allclose(c, c2):
            break
        c = c2
    return lab


def stratified(sites: pd.DataFrame, n_reg=8, seed=0) -> np.ndarray:
    """권역별 용량을 G1/G2에 균등 배분. 큰 발전소부터, 권역 내 용량이 적은 쪽에 넣는다."""
    xy = np.c_[sites.lat.to_numpy() * 111, sites.lon.to_numpy() * 90]
    lab = kmeans(xy, n_reg, seed)
    cap = sites.capacity_kw.to_numpy()
    g1 = np.zeros(len(sites), bool)
    rc = np.zeros((n_reg, 2)); tc = np.zeros(2)
    for i in np.argsort(-cap, kind="stable"):
        r = lab[i]
        diff = rc[r, 0] - rc[r, 1]
        j = 0 if (diff < 0 or (diff == 0 and tc[0] <= tc[1])) else 1
        g1[i] = j == 0; rc[r, j] += cap[i]; tc[j] += cap[i]
    return g1


def valid(g1, cap):
    return cap[g1].sum() >= MIN_CAP and cap[~g1].sum() >= MIN_CAP


if __name__ == "__main__":
    name = sys.argv[1] if len(sys.argv) > 1 else "full_l2_k"
    sites = load_sites(); cap = sites.capacity_kw.to_numpy(); ids = sites.site_id.to_numpy()
    smp = load_train_smp()
    act = pd.read_parquet(f"{OUT}/val_act.parquet"); pred = pd.read_parquet(f"{OUT}/val_pred_{name}.parquet")
    def pen(g1):
        gr = {"G1": [c for c in ids[g1] if c in act.columns], "G2": [c for c in ids[~g1] if c in act.columns]}
        return penalty(pred, act, gr, smp)
    ref = (sites.current_group == "A").to_numpy()
    r0 = pen(ref); lb = r0["one_pool_bound"]
    print(f"1그룹 하한 {lb/1e6:.1f}M")
    print(f"참조구성      {r0['total']/1e6:.1f}M (+{r0['total']/lb-1:.2%})  G1cap {cap[ref].sum():.0f}")
    rows = []
    for n_reg in (4, 6, 8, 12, 16):
        for seed in range(3):
            g = stratified(sites, n_reg, seed)
            if not valid(g, cap):
                continue
            t = pen(g)["total"]; rows.append((n_reg, seed, t, cap[g].sum()))
    df = pd.DataFrame(rows, columns=["n_reg", "seed", "pen", "g1cap"])
    df["vs_bound"] = df.pen / lb - 1
    print(df.assign(pen=lambda x: (x.pen/1e6).round(1), vs_bound=lambda x: x.vs_bound.map("{:.2%}".format)).to_string(index=False))
    rng = np.random.default_rng(1); R = []
    for _ in range(100):
        g = np.zeros(len(cap), bool); c = 0
        for i in rng.permutation(len(cap)):
            if c >= sum(cap) / 2: break
            g[i] = True; c += cap[i]
        if valid(g, cap): R.append(pen(g)["total"])
    R = np.array(R) / lb - 1
    print(f"랜덤 100개: 하한 대비 min {R.min():.2%} 중앙 {np.median(R):.2%} max {R.max():.2%}")
    # 최종 규칙: 사전에 정한 n_reg=8, seed=0 (검증 결과로 고르지 않음 → 과적합 방지, 위 표는 확인용)
    g = stratified(sites, 8, 0)
    assert valid(g, cap)
    out = pd.DataFrame({"site_id": ids, "group": np.where(g, "G1", "G2")})
    out.to_csv(f"{OUT}/composition.csv", index=False)
    print(f"저장 composition.csv  G1 {g.sum()}개 {cap[g].sum():.1f}kW / G2 {(~g).sum()}개 {cap[~g].sum():.1f}kW")
