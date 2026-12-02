"""외부 소스 2단계: NOAA GFS 00 UTC 실행 — 0.25° 1시간 간격 일사량·전운량 + 0.5° 3시간 간격 보조 변수.

출처·자격은 gfs_download.py와 동일 (NOAA 공공 영역, AWS Open Data noaa-gfs-bdp-pds, 같은 주소 재다운로드 가능).
- 0.25°: https://noaa-gfs-bdp-pds.s3.amazonaws.com/gfs.YYYYMMDD/00/atmos/gfs.t00z.pgrb2.0p25.fFFF  (FFF=019..036)
    DSWRF(surface, 평균), TCDC(entire atmosphere, 평균)
- 0.5°:  .../gfs.t00z.pgrb2.0p50.fFFF (FFF=021,024,...,036)
    LCDC/MCDC/HCDC(층별 운량, 평균), PWAT(가강수량, 순간), TMP·RH(2 m, 순간)
- 평균 레코드의 누적 창(예: "18-21 hour ave")을 .idx에서 읽어 함께 저장 → 1시간(또는 3시간) 평균으로 환산.
- 공개 시각: 각 .idx(데이터 파일 업로드 뒤 생성)의 Last-Modified를 저장. 08:00 UTC(D-1 17:00 KST) 이후면 피처 단계에서 그날 제외.
- 공간: 고정 영역 33~39°N, 124~131°E만 저장 (발전소 위치·용량 미사용).

    python src/gfs25_download.py 2021-06-01 2026-05-31 --workers 64
"""
import os, re, time, argparse, datetime as dt
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
import threading
import numpy as np
import eccodes
_LOCK = threading.Lock()

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", "gfs25")
BASE = "https://noaa-gfs-bdp-pds.s3.amazonaws.com"
L25 = list(range(19, 37))
L50 = [21, 24, 27, 30, 33, 36]
V25 = [("DSWRF", "surface", True), ("TCDC", "entire atmosphere", True)]
V50 = [("LCDC", "low cloud layer", True), ("MCDC", "middle cloud layer", True), ("HCDC", "high cloud layer", True),
       ("PWAT", "entire atmosphere (considered as a single layer)", False),
       ("TMP", "2 m above ground", False), ("RH", "2 m above ground", False)]
LAT0, LAT1, LON0, LON1 = 33.0, 39.0, 124.0, 131.0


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
    with _LOCK:      # eccodes는 스레드 안전하지 않음
        return _decode(buf)


def _decode(buf):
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


def one(day, res, lead, vars_):
    key = f"gfs.{day:%Y%m%d}/00/atmos/gfs.t00z.pgrb2.{res}.f{lead:03d}"
    raw, hdr = get(f"{BASE}/{key}.idx")
    idx = raw.decode().splitlines()
    out, win = {}, {}
    for name, level, ave in vars_:
        for i, line in enumerate(idx):
            p = line.split(":")
            if p[3] == name and p[4] == level and (("ave" in p[5]) == ave):
                if ave:
                    m = re.match(r"(\d+)-(\d+) hour ave", p[5]); win[name] = int(m.group(1))
                start = int(p[1]); end = int(idx[i + 1].split(":")[1]) - 1
                out[name], lat, lon = decode(get(f"{BASE}/{key}", (start, end))[0])
                break
        else:
            raise KeyError(f"{key} {name}")
    return out, win, hdr["Last-Modified"], lat, lon


def do_day(day):
    fn = os.path.join(RAW, f"{day:%Y%m%d}.npz")
    if os.path.exists(fn):
        return "skip"
    res = {}; lms = []
    for tag, rs, leads, vars_ in (("25", "0p25", L25, V25), ("50", "0p50", L50, V50)):
        arrs = {n: [] for n, _, _ in vars_}; wins = {n: [] for n, _, a in vars_ if a}
        for lead in leads:
            o, w, lm, lat, lon = one(day, rs, lead, vars_)
            for n in arrs:
                arrs[n].append(o[n])
            for n in wins:
                wins[n].append(w[n])
            lms.append(lm)
        res[f"lat{tag}"] = lat; res[f"lon{tag}"] = lon; res[f"leads{tag}"] = np.array(leads)
        for n in arrs:
            res[f"{n}{tag}"] = np.stack(arrs[n])
        for n in wins:
            res[f"win_{n}{tag}"] = np.array(wins[n])
    np.savez_compressed(fn + ".tmp.npz", lastmod=np.array(lms), **res)
    os.replace(fn + ".tmp.npz", fn)
    return "ok"


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("start"); ap.add_argument("end")
    ap.add_argument("--workers", type=int, default=64); a = ap.parse_args()
    os.makedirs(RAW, exist_ok=True)
    s = dt.date.fromisoformat(a.start) - dt.timedelta(days=1); e = dt.date.fromisoformat(a.end) - dt.timedelta(days=1)
    days = [s + dt.timedelta(days=i) for i in range((e - s).days + 1)]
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
