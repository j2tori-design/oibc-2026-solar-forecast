"""외부 소스 3단계 (NOAA, 공공 영역, AWS Open Data, 같은 주소 재다운로드 가능)
1) GEFS 앙상블 평균(geavg)·표준편차(gespr), 00 UTC 실행, 0.5° 3시간 평균 DSWRF·TCDC
   https://noaa-gefs-pds.s3.amazonaws.com/gefs.YYYYMMDD/00/atmos/pgrb2ap5/{geavg|gespr}.t00z.pgrb2a.0p50.fFFF  (FFF=021..036)
2) GFS 직전 실행(대상일 D-2 18 UTC), 0.5° DSWRF·TCDC
   https://noaa-gfs-bdp-pds.s3.amazonaws.com/gfs.YYYYMMDD/18/atmos/gfs.t18z.pgrb2.0p50.fFFF  (FFF=027..042)
- 공개 시각: .idx Last-Modified 저장. GEFS 00Z ≈ 03:5x UTC, GFS 18Z ≈ 전날 21:4x UTC → 모두 D-1 08:00 UTC 이전. 이후면 피처 단계에서 제외.
- 공간: 고정 영역 33~39N, 124~131E (발전소 위치·용량 미사용).
저장: data/ens/YYYYMMDD.npz (YYYYMMDD = 대상일 D-1 = GEFS 발행일)

    python src/ens_download.py 2021-06-01 2026-05-31 --workers 48
"""
import os, re, time, argparse, datetime as dt, threading
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np
import eccodes

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", "ens")
LAT0, LAT1, LON0, LON1 = 33.0, 39.0, 124.0, 131.0
VARS = [("DSWRF", "surface"), ("TCDC", "entire atmosphere")]
_LOCK = threading.Lock()


def get(url, rng=None, tries=6):
    for k in range(tries):
        try:
            req = urllib.request.Request(url)
            if rng:
                req.add_header("Range", f"bytes={rng[0]}-{rng[1]}")
            with urllib.request.urlopen(req, timeout=90) as r:
                return r.read(), r.headers
        except Exception:
            if k == tries - 1:
                raise
            time.sleep(1 + 2 * k)


def decode(buf):
    with _LOCK:
        gid = eccodes.codes_new_from_message(buf)
        try:
            ni, nj = eccodes.codes_get(gid, "Ni"), eccodes.codes_get(gid, "Nj")
            lat1 = eccodes.codes_get(gid, "latitudeOfFirstGridPointInDegrees")
            d = eccodes.codes_get(gid, "jDirectionIncrementInDegrees")
            v = eccodes.codes_get_values(gid).reshape(nj, ni)
        finally:
            eccodes.codes_release(gid)
    lats = lat1 - d * np.arange(nj); lons = d * np.arange(ni)
    yi = (lats >= LAT0 - 1e-6) & (lats <= LAT1 + 1e-6); xi = (lons >= LON0 - 1e-6) & (lons <= LON1 + 1e-6)
    return v[np.ix_(yi, xi)].astype("float32"), lats[yi], lons[xi]


def one(url):
    raw, hdr = get(url + ".idx")
    idx = raw.decode().splitlines()
    out, win = {}, {}
    for name, level in VARS:
        for i, line in enumerate(idx):
            p = line.split(":")
            if p[3] == name and p[4] == level and "ave" in p[5]:
                win[name] = int(re.match(r"(\d+)-(\d+) hour ave", p[5]).group(1))
                start = int(p[1]); end = int(idx[i + 1].split(":")[1]) - 1
                out[name], lat, lon = decode(get(url, (start, end))[0])
                break
        else:
            raise KeyError(f"{url} {name}")
    return out, win, hdr["Last-Modified"], lat, lon


SRC = {
    "avg": (lambda d, l: f"https://noaa-gefs-pds.s3.amazonaws.com/gefs.{d:%Y%m%d}/00/atmos/pgrb2ap5/geavg.t00z.pgrb2a.0p50.f{l:03d}", 0, list(range(21, 37, 3))),
    "spr": (lambda d, l: f"https://noaa-gefs-pds.s3.amazonaws.com/gefs.{d:%Y%m%d}/00/atmos/pgrb2ap5/gespr.t00z.pgrb2a.0p50.f{l:03d}", 0, list(range(21, 37, 3))),
    "g18": (lambda d, l: f"https://noaa-gfs-bdp-pds.s3.amazonaws.com/gfs.{d:%Y%m%d}/18/atmos/gfs.t18z.pgrb2.0p50.f{l:03d}", -1, list(range(27, 43, 3))),
}


def do_day(day):
    fn = os.path.join(RAW, f"{day:%Y%m%d}.npz")
    if os.path.exists(fn):
        return "skip"
    res = {}; lms = []
    for tag, (urlf, doff, leads) in SRC.items():
        run_day = day + dt.timedelta(days=doff)
        arrs = {n: [] for n, _ in VARS}; wins = {n: [] for n, _ in VARS}
        for l in leads:
            o, w, lm, lat, lon = one(urlf(run_day, l))
            for n in arrs:
                arrs[n].append(o[n]); wins[n].append(w[n])
            lms.append(lm)
        res["lat"] = lat; res["lon"] = lon; res[f"leads_{tag}"] = np.array(leads)
        for n in arrs:
            res[f"{n}_{tag}"] = np.stack(arrs[n]); res[f"win_{n}_{tag}"] = np.array(wins[n])
    np.savez_compressed(fn + ".tmp.npz", lastmod=np.array(lms), **res)
    os.replace(fn + ".tmp.npz", fn)
    return "ok"


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("start"); ap.add_argument("end")
    ap.add_argument("--workers", type=int, default=48); a = ap.parse_args()
    os.makedirs(RAW, exist_ok=True)
    s = dt.date.fromisoformat(a.start) - dt.timedelta(days=1); e = dt.date.fromisoformat(a.end) - dt.timedelta(days=1)
    days = [s + dt.timedelta(days=i) for i in range((e - s).days + 1)]
    # 평가 기간 먼저 (결측 시 치명적), 그 다음 학습 기간
    days = sorted(days, key=lambda d: (d < dt.date(2025, 5, 31), d))
    t0 = time.time(); fails = []
    with ThreadPoolExecutor(a.workers) as ex:
        futs = {ex.submit(do_day, d): d for d in days}
        for n, f in enumerate(as_completed(futs), 1):
            try:
                f.result()
            except Exception as err:
                fails.append((str(futs[f]), repr(err)[:150]))
            if n % 50 == 0:
                print(f"[{time.time()-t0:6.0f}s] {n}/{len(days)} 완료, 실패 {len(fails)}", flush=True)
    print(f"끝: {len(days)}일, 실패 {len(fails)}", fails[:20], flush=True)
