"""외부 소스: NOAA GFS 0.5° (AWS Open Data, noaa-gfs-bdp-pds) — 하루전 지표 일사량(DSWRF)·전운량(TCDC).

출처·자격 (공지 5·6항)
- 주소: https://noaa-gfs-bdp-pds.s3.amazonaws.com/gfs.YYYYMMDD/00/atmos/gfs.t00z.pgrb2.0p50.fFFF (+ .idx)
- NOAA 자료는 공공 영역(public domain), AWS Registry of Open Data로 누구나 무료·인증 없이 같은 주소에서 재다운로드 가능.
- 공개 시각: 대상일 D 예측에는 D-1 00 UTC 실행만 사용. 각 파일의 S3 LastModified(업로드 시각)를 함께 기록하며
  2021~2026 표본은 모두 D-1 03:3x~03:5x UTC(= 12:3x~12:5x KST)로 예측시점(D-1 17:00 KST = 08:00 UTC) 이전.
  다운로드 시 LastModified가 08:00 UTC 이후인 파일은 사용하지 않는다(로그에 기록).
- 대상일 D의 KST 03~21시(UTC D-1 18:00 ~ D 12:00) → 리드 f21~f36 (3시간 평균 블록으로 환산).
- 공간: 발전소 위치와 무관하게 미리 정한 고정 영역(북위 33~39°, 동경 124~131°, 한반도 남부 전체)만 잘라 저장.

    python src/gfs_download.py 2021-06-01 2026-05-31 --workers 32
"""
import os, sys, re, time, argparse, datetime as dt
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", "gfs")
BASE = "https://noaa-gfs-bdp-pds.s3.amazonaws.com"
LEADS = [21, 24, 27, 30, 33, 36]   # 0.5° 파일은 3시간 간격
VARS = [("DSWRF", "surface"), ("TCDC", "entire atmosphere")]
LAT0, LAT1, LON0, LON1 = 33.0, 39.0, 124.0, 131.0
CUTOFF_UTC_HOUR = 8   # D-1 17:00 KST


def get(url, rng=None, tries=5, head=False):
    for k in range(tries):
        try:
            req = urllib.request.Request(url, method="HEAD" if head else "GET")
            if rng:
                req.add_header("Range", f"bytes={rng[0]}-{rng[1]}")
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.headers if head else r.read()
        except Exception as e:
            if k == tries - 1:
                raise
            time.sleep(1 + 2 * k)


def decode(buf):
    import eccodes
    gid = eccodes.codes_new_from_message(buf)
    try:
        ni, nj = eccodes.codes_get(gid, "Ni"), eccodes.codes_get(gid, "Nj")
        lat1 = eccodes.codes_get(gid, "latitudeOfFirstGridPointInDegrees")
        dlat = eccodes.codes_get(gid, "jDirectionIncrementInDegrees")
        v = eccodes.codes_get_values(gid).reshape(nj, ni)
    finally:
        eccodes.codes_release(gid)
    lats = lat1 - dlat * np.arange(nj); lons = dlat * np.arange(ni)
    yi = (lats >= LAT0 - 1e-6) & (lats <= LAT1 + 1e-6); xi = (lons >= LON0 - 1e-6) & (lons <= LON1 + 1e-6)
    return v[np.ix_(yi, xi)].astype("float32"), lats[yi], lons[xi]


def one(day: dt.date, lead: int):
    """day = 발행일(D-1). 반환: {var: array}, lastmodified"""
    key = f"gfs.{day:%Y%m%d}/00/atmos/gfs.t00z.pgrb2.0p50.f{lead:03d}"
    idx = get(f"{BASE}/{key}.idx").decode().splitlines()
    hdr = get(f"{BASE}/{key}", head=True)
    lm = hdr["Last-Modified"]
    out = {}
    for name, level in VARS:
        for i, line in enumerate(idx):
            p = line.split(":")
            if p[3] == name and p[4] == level and "ave" in p[5]:
                start = int(p[1]); end = int(idx[i + 1].split(":")[1]) - 1
                out[name], lat, lon = decode(get(f"{BASE}/{key}", (start, end)))
                break
    return out, lm, lat, lon


def do_day(day: dt.date):
    fn = os.path.join(RAW, f"{day:%Y%m%d}.npz")
    if os.path.exists(fn):
        return day, "skip"
    arrs = {n: [] for n, _ in VARS}; lms = []
    for lead in LEADS:
        o, lm, lat, lon = one(day, lead)
        for n, _ in VARS:
            arrs[n].append(o[n])
        lms.append(lm)
    np.savez_compressed(fn, lat=lat, lon=lon, leads=np.array(LEADS),
                        lastmod=np.array(lms), **{n: np.stack(v) for n, v in arrs.items()})
    return day, max(lms)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("start"); ap.add_argument("end")
    ap.add_argument("--workers", type=int, default=32); a = ap.parse_args()
    os.makedirs(RAW, exist_ok=True)
    # 발행일 = 대상일 - 1
    s = dt.date.fromisoformat(a.start) - dt.timedelta(days=1); e = dt.date.fromisoformat(a.end) - dt.timedelta(days=1)
    days = [s + dt.timedelta(days=i) for i in range((e - s).days + 1)]
    t0 = time.time(); fails = []
    with ThreadPoolExecutor(a.workers) as ex:
        futs = {ex.submit(do_day, d): d for d in days}
        for n, f in enumerate(as_completed(futs), 1):
            try:
                f.result()
            except Exception as err:
                fails.append((futs[f], repr(err)[:120]))
            if n % 50 == 0:
                print(f"[{time.time()-t0:6.0f}s] {n}/{len(days)} 완료, 실패 {len(fails)}", flush=True)
    print(f"끝: {len(days)}일, 실패 {len(fails)}", fails[:10])
