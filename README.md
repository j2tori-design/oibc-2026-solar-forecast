# 태양광 집합자원 구성과 하루 전 발전량 예측 — 가격 가중 페널티 줄이기

> **2026 POSTECH OIBC Big Data Challenge (제6회 POSTECH-UNIST-KAIST AI & 데이터사이언스 경진대회) · 개인 참가 (j2tori · 전건우) · 2026.10–11**
>
> 태양광 발전소 253곳을 두 집합(G1, G2)으로 나누고, 집합별 시간 발전량을 **전날 17:00 기준으로** 예측합니다.
> 오차는 그 시각의 전력가격(SMP)과 시간대 가중치(11~15시 3배)로 정산됩니다.

## 한눈에 보기

| | 내용 |
|---|---|
| **검증 페널티** | 기준선 2,081M → **1,719.1M (−17.4%)** · 검증 구간 2024-06 ~ 2025-05, 학습 2021-06 ~ 2024-05 |
| **데이터 시점 보장** | 외부 예보 파일마다 공개 시각(S3 `Last-Modified`)을 저장하고, 예측 시점(D-1 17:00 KST) 이후 공개된 날은 자동으로 결측 처리 |
| **수집 배치** | NOAA GFS·GEFS 5년치(2021-06 ~ 2026-05)를 병렬 수집. 재시도, 이미 받은 날 건너뛰기, 임시 파일 → `os.replace` 원자적 교체, 실패한 날은 멈추지 않고 모아서 보고 |
| **제출 형식 검사** | `check_submission.py`가 253개소 배정·그룹 용량 ≥ 20,000 kW·17,520행·시각 일치·중복·음수를 제출 전에 확인 |
| **기록한 실패** | 채택하지 않은 시도 12가지를 검증 수치와 함께 기록 (예: 앙상블 피처 81개 전체 추가는 악화, 요약 6개만 쓰면 개선) |

```mermaid
flowchart LR
    D["대회 데이터<br/>발전량·예보 A/B·SMP"] --> F["피처<br/>common.feat_set"]
    N["NOAA GFS / GEFS<br/>*_download.py<br/>공개 시각 저장"] --> P["시점 필터<br/>D-1 08:00 UTC 이후 공개분 제외"]
    P --> F
    F --> M["발전소별 설비이용률 모델<br/>Huber extra-trees + LightGBM"]
    M --> G["그룹 합산<br/>composition.py"]
    G --> C["check_submission.py<br/>형식 검사"]
```

## 빠른 실행

```bash
pip install -r requirements.txt
python src/validate.py full_l2 && python src/composition.py full_l2   # 시간 분할 검증 → 그룹 구성 out/composition.csv
python src/predict.py --weight none --tag v2 && python src/check_submission.py out/composition.csv out/forecast_v2.csv
```

대회 배포 파일(`sites.csv`, `smp.csv`, `train/`, `test/`)을 `data/`에 두어야 합니다. v2는 외부 자료 없이 재현되는 가장 좋은 버전입니다. v3~v5(외부 예보 사용) 실행법은 아래 버전별 상세에 있습니다.

> **데이터는 포함하지 않았습니다.** 대회 배포 데이터와 그로부터 만든 예측·중간 산출물(`data/`, `out/`)은 저장소에 넣지 않았습니다. NOAA 자료는 공공 영역이라 스크립트로 누구나 다시 받을 수 있습니다.

## 한계

- 수치는 모두 **내부 시간 분할 검증** 결과입니다. 평가 구간(2025-06 ~ 2026-06) 점수는 이 저장소에 없습니다.
- 그룹 구성은 학습 구간 기준으로 정해 평가 기간 내내 고정했습니다. 2024년에 새로 편입된 105개소처럼 이력이 짧은 발전소가 늘면 구성의 근거가 약해집니다.
- 외부 예보는 한반도 고정 영역의 요약값만 쓰고, 발전소별 위치에 맞춘 값은 쓰지 않았습니다.

## 저장소 구성

| 경로 | 내용 |
|---|---|
| `src/common.py` | 데이터 적재, 피처 세트(`feat_set`), 대회식 페널티 `penalty()` |
| `src/*_download.py`, `src/*_features.py` | NOAA GFS 0.5°·0.25°, GEFS 수집과 피처 |
| `src/validate*.py` | 시간 분할 검증 실험 |
| `src/composition.py`, `src/composition_search.py` | 그룹 구성 |
| `src/predict.py` | 전체 재학습과 예측 |
| `src/check_submission.py` | 제출 형식 검사 |

---

# 버전별 상세

## 재현 절차
```bash
pip install pandas numpy pyarrow lightgbm holidays
python src/validate2.py          # (선택) 시간분할 검증: 학습 2021-06~2024-05 / 검증 2024-06~2025-05
python src/composition.py full_l2  # 그룹 구성 → out/composition.csv (validate.py 산출물 필요)
python src/predict.py --weight none --seeds 2 --tag v1   # 전체 재학습·예측 → out/forecast_v1.csv
python src/check_submission.py out/composition.csv out/forecast_v1.csv
```
`data/`에 대회 배포 파일(sites.csv, smp.csv, train/, test/)을 둔다.

## v1 요약
- **구성**: 위경도 8권역 k-means(seed 0, 사전 고정)로 권역별 용량을 G1/G2에 반씩 배분. 학습 구간 데이터만 사용.
  근거: 페널티 |e1|+|e2| ≥ |e1+e2| → 두 그룹이 전체의 축소판일수록 하한(1그룹)에 근접.
- **예측**: 발전소별 설비이용률 LightGBM 2종(sid 사용 L63 / sid 미사용 L31) × 시드 2 평균 → 그룹 합산.
- **피처**: 자기 관측소 A·B 예보(round17, 결손은 같은 대상시각 round10으로 대체), round10 값과 차이,
  인접시각·주간 평균(같은 발행분), 전 관측소 평균·표준편차, 태양기하, 달력(요일·공휴일), 메타.
- **검증(2024-06~2025-05)**: 페널티 기준선 2,081M → v1 1,906M (−8.4%). 전역 배율 조정 불필요(1.0 최적).

## v2
`python src/predict.py --weight none --tag v2` → `out/forecast_v2.csv` (구성은 v1과 동일)
- L63(sid 사용) 1 : extra-trees(sid 미사용) 2 평균. 검증 1,875M (v1 대비 −1.6%, 기준선 대비 −9.9%).

## v3 — 외부 소스 NOAA GFS 추가
```bash
pip install eccodes
python src/gfs_download.py 2021-06-01 2026-05-31 --workers 32   # data/gfs/YYYYMMDD.npz (발행일 기준)
python src/gfs_features.py                                      # 커버리지 확인
python src/validate_gfs.py                                      # (선택) 검증
python src/predict.py --weight none --tag v3                    # → out/forecast_v3.csv
```
- v2와 같은 모델 설정에 GFS 공통 피처 86개(DSWRF·TCDC × 고정 1°상자 42개 + 영역 평균)를 추가.
- **검증 1,777M** (v2 1,875M 대비 −5.2%, 기준선 대비 −14.6%). 단독: ET 1,787M / L63 1,815M. GFS 피처 gain 비중 약 83%.

### 외부 소스 명세 (공지 기준)
| 항목 | 내용 |
|---|---|
| 자료 | NOAA GFS 0.5° pgrb2, 00 UTC 실행, 리드 f21~f36(3시간 간격) |
| 주소 | `https://noaa-gfs-bdp-pds.s3.amazonaws.com/gfs.YYYYMMDD/00/atmos/gfs.t00z.pgrb2.0p50.fFFF` (+`.idx`) |
| 이용 조건 | 미국 정부 자료(공공 영역), AWS Registry of Open Data — 무료·무인증·상업 이용 가능, 같은 주소 재다운로드 |
| 변수 | DSWRF(지표, 평균), TCDC(전층, 평균) |
| 공개 시각 근거 | 각 파일 S3 Last-Modified를 npz에 저장. 1,826일 중앙값 발행일 03:45 UTC(12:45 KST), 최소 03:38 UTC. **08:00 UTC(D-1 17:00 KST) 이후 업로드된 2일은 자동 제외**(결측 처리) |
| 대상일 매핑 | 대상일 D ← D-1 00 UTC 실행만 사용 |
| 공간 처리 | 발전소 위치·용량과 무관하게 미리 정한 고정 영역 33~39°N, 124~131°E를 1°×1° 상자로 평균 → **모든 발전소에 같은 값** |
| 시간 처리 | 6시간 누적평균 → 3시간 블록 평균 환산 → 블록 중심 사이 선형보간으로 시간(우측닫힘, 구간 중앙) 값 |

## v4 — GFS 0.25° 1시간 자료 + Huber 손실
```bash
pip install eccodes
python src/gfs25_download.py 2021-06-01 2026-05-31 --workers 64   # data/gfs25/YYYYMMDD.npz (발행일 기준)
python src/gfs25_features.py                                       # 커버리지 확인
python src/validate_gfs25.py 2 ET --alpha 0.3 --tag h30            # (선택) 검증, 다른 구성원도 같은 방식
python src/predict.py --weight none --tag v4                       # → out/forecast_v4.csv
```
- 피처: v3의 0.5° 피처 대신 `gfs25_features.py` 사용
  - 0.25° **1시간 평균** DSWRF·TCDC: 1°상자 42개 + 영역평균·표준편차. 리드 l의 (l-1, l] 평균이 우측닫힘 ts와 정확히 일치하므로 보간이 없음
  - 0.5° 층별 운량(하·중·상층 3시간 평균), 가강수량·2 m 기온·습도(순간값 보간): 고정 6권역 + 영역평균
  - 영역 일사량의 앞뒤 시간, 대상일 합계·최대, 운량 일평균
- 모델: Huber 손실 extra-trees 3종(alpha 0.15/0.30/0.45, sid 미사용) + Huber L63(sid 사용), 같은 비중 평균
- **검증 1,742M** (v3 1,777M 대비 −2.0%, v2 대비 −7.1%, 기준선 대비 −16.3%)

| 검증 단계 | 페널티 |
|---|---|
| v3 블렌드 (L2, 0.5° 피처) | 1,777.3M |
| ET Huber α0.30, 0.5° 피처 | 1,764.9M |
| ET Huber α0.30, 0.25° 피처 | 1,752.0M |
| ET Huber α0.30, 0.25°+0.5° 피처 | 1,770.6M (중복으로 악화 → 0.25°만 사용) |
| v4 블렌드 | 1,742.1M |

### 외부 소스 명세 추가분 (v4)
| 항목 | 내용 |
|---|---|
| 주소 | `.../gfs.YYYYMMDD/00/atmos/gfs.t00z.pgrb2.0p25.fFFF` (FFF=019~036), `...pgrb2.0p50.fFFF` (021~036, 3시간 간격) |
| 변수 | 0.25°: DSWRF(지표, 평균), TCDC(전층, 평균) / 0.5°: LCDC·MCDC·HCDC(평균), PWAT, TMP·RH(2 m) |
| 공개 시각 근거 | 파일별 .idx Last-Modified 저장. 1,825일 중앙값 발행일 03:46 UTC(12:46 KST). 08:00 UTC 이후 3일은 자동 제외 |
| 결측 | 2022-11-30(원본 손상, 학습 기간)만 결측. 평가 기간 주간 결측 0 |
| 공간 처리 | 고정 영역 1°상자 / 고정 6권역 (위도 33–35·35–37·37–39 × 경도 124–127.5·127.5–131). 발전소 위치·용량 미사용, 모든 발전소 같은 값 |

## v5 (현재 최선) — GEFS 앙상블 요약 + 피처 세트 다양화
```bash
python src/ens_download.py 2021-06-01 2026-05-31 --workers 48    # data/ens/YYYYMMDD.npz
python src/ens_features.py                                       # 커버리지 확인
python src/validate_gfs25.py 5 ET --alpha 0.3 --tag h30          # (선택) 검증
python src/predict.py --weight none --tag v5                     # → out/forecast_v5.csv
```
- 피처 세트 (`common.feat_set`)
  - g5 = 기본 + 0.25° GFS 피처(v4) + 앙상블 요약 6개: GEFS 평균 일사량, 앙상블 표준편차(일사량·운량), 상대 불확실성, 직전 GFS 18Z 일사량과 그 차이
  - g1 = 기본 + 0.5° GFS 3시간 피처(v3)
- 모델: g5에서 Huber ET 3종(α 0.15/0.30/0.45)과 Huber L63, g1에서 Huber ET 3종. 7개 모델을 같은 비중으로 평균
- **검증 1,719.1M** (v4 1,742.1M 대비 −1.3%, v2 대비 −8.3%, 기준선 대비 −17.4%)

| 검증 | 페널티 |
|---|---|
| ET Huber α0.30: g2(0.25°) / g4(+앙상블 피처 81개 전체) / g5(+요약 6개) | 1,752.0 / 1,761.9 / 1,732.9M |
| 앙상블: g5 4개 / g5+g1 7개 / g5+g2+g1 11개 / 13개 전부 | 1,729.5 / **1,719.1** / 1,722.3 / 1,723.3M |

### 외부 소스 명세 추가분 (v5)
| 항목 | 내용 |
|---|---|
| GEFS 주소 | `https://noaa-gefs-pds.s3.amazonaws.com/gefs.YYYYMMDD/00/atmos/pgrb2ap5/{geavg,gespr}.t00z.pgrb2a.0p50.fFFF` (FFF=021~036, 3시간 간격) |
| GFS 직전 실행 | `https://noaa-gfs-bdp-pds.s3.amazonaws.com/gfs.YYYYMMDD/18/atmos/gfs.t18z.pgrb2.0p50.fFFF` (대상일 D-2 18 UTC, FFF=027~042) |
| 이용 조건 | NOAA 공공 영역, AWS Open Data (무료·무인증·상업 이용 가능, 같은 주소 재다운로드) |
| 변수 | DSWRF(지표, 평균), TCDC(전층, 평균). GEFS는 앙상블 평균·표준편차 |
| 공개 시각 근거 | 파일별 .idx Last-Modified 저장(GEFS 00Z ≈ 03:5x UTC, GFS 18Z ≈ 전날 21:4x UTC). 08:00 UTC 이후인 날은 자동 제외 → 주간 결측 학습 0.6%, 평가 1.1% |
| 공간 처리 | 고정 영역 1°상자 / 고정 6권역 평균. 실제로 쓰는 것은 영역 전체 요약값뿐. 모든 발전소에 같은 값 |

## 시도했지만 채택하지 않은 것 (검증 2024-06~2025-05, 층화구성 기준)
| 시도 | 결과 |
|---|---|
| 11~15시 k=3 학습 가중 / L1 목적함수 | 악화 (+0.7% / +3.8%) |
| 그룹 직접모델(전 관측소 넓은 열, 합성 이력) | 단독 +15%, 30% 블렌드 −0.25% (복잡도 대비 미미) |
| 그룹 단위 중앙값 보정(L1/분위수) | 악화 (+0.2~+6.8%) |
| 발전소별 청천 상한(envelope) 피처/비율 타깃 | 악화 (+2.7% / +3.4%) |
| 용량·거리 피처 제거 | 악화 (+2%) — 대형 발전소 클리핑 정보 필요 |
| 전역 배율 0.95/1.05 | 악화 (+9.5% / +10%) |
| v3 예측 기반 그룹 구성 국소탐색 | 날짜 반분 교차확인에서 −0.05~0.12%뿐 → 층화구성 유지 |
| 열 샘플링 0.3/0.7, 반복 2500, min_child 300 | ±0.3% 이내 (잡음 수준) |
| 학습 SMP 가중 (Huber와 함께) | 악화 (+1.8%) |
| 앙상블 피처 81개 전체 추가 | 악화 (+0.6%) — 요약 6개만 쓰면 개선 |
| 결측 실측=0 규칙 대응 | 학습 기간 운영 중 결측 0건 → 대응할 근거 없음 |
| 시간대·월별 사후 보정 | 주요 시간대 편향 ±1% 이내라 효과 없음 |

해석: 발전소별 과거 이력 의존(sid, envelope)은 2024년 신규 편입 105개소 때문에 일반화를 해친다 → 무작위성이 큰 extra-trees가 유리.

## 규정 준수
- 평가 기간 SMP, 평가 기간 전체 통계 미사용. holidays 패키지(MIT)로 공휴일만 계산.
- 외부 데이터는 NOAA GFS 하나뿐(v3·v4 명세). v1·v2는 외부 데이터 미사용.
- 그룹·배율·가중치는 내부 검증으로만 결정 (리더보드 기반 조정 없음).
