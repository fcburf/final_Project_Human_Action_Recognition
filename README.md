# Human Action Recognition: Squat · Jumping Jack · Lunge

MediaPipe 3D 키포인트로 홈트레이닝 동작 3가지를 분류하는 프로젝트입니다.
(AI & Machine Learning 2026-2 기말 프로젝트)

- **클래스:** `squat`, `jumpingjack`, `lunge`
- **입력:** MediaPipe BlazePose world landmarks (33 관절 × xyz), 30프레임(약 1초) 창
- **모델:** 수업 제공 베이스라인 MLP (`p3_train_mlp.py`)와 같은 구조 + 입력 전처리 실험, LSTM 비교
- **최종 모델:** MLP + 방향 정규화 + 좌우 반전 증강 (`checkpoints/final_mlp.pth`)

## 결과 요약

### 교차검증 (학습 영상 20개, 영상 단위 6-fold × 시드 3)

| 모델 / 입력 | 정확도 | squat | lunge | jumping jack |
|---|---|---|---|---|
| 베이스라인 MLP (원래 좌표) | 0.887 ± 0.083 | 0.78 | 0.91 | 0.98 |
| MLP + 방향 정규화 | 0.911 ± 0.086 | 0.90 | 0.91 | 0.98 |
| MLP + 관절 각도 특징 | 0.839 ± 0.073 | 0.83 | 0.80 | 0.94 |
| LSTM + 방향 정규화 | 0.916 ± 0.054 | 0.86 | 0.94 | 0.94 |
| **MLP + 방향 정규화 + 좌우 반전 (최종 선택)** | **0.946 ± 0.047** | 0.92 | 0.96 | 0.98 |

### 테스트 (학습에 쓰지 않은 채널·사람의 영상 14개, 시드 3)

모델은 교차검증 결과로 먼저 고정한 뒤 테스트 세트는 마지막에 한 번만 평가했습니다.

| 모델 | 30프레임 창 정확도 | 영상 단위(다수결) | squat | lunge | jumping jack |
|---|---|---|---|---|---|
| 베이스라인 MLP (원래 좌표) | **0.952 ± 0.006** | 1.000 | 0.99 | 0.89 | 0.97 |
| MLP + 방향 정규화 | 0.864 ± 0.010 | 0.881 | 0.99 | 0.56 | 0.97 |
| LSTM + 방향 정규화 + 좌우 반전 | 0.911 ± 0.021 | 0.952 | 0.99 | 0.76 | 0.95 |
| 최종 MLP + 방향 정규화 + 좌우 반전 | 0.893 ± 0.038 | 0.905 | 0.99 | 0.71 | 0.94 |

**교차검증에서 좋았던 방향 정규화가 테스트에서는 오히려 런지 정확도를 떨어뜨렸습니다.**
오류는 측면 런지 테스트 영상 2개(`Q3_UY2HUey0`, `R1f94dzLd1w`)의 lunge → squat 오분류에 몰려 있습니다.
자세한 분석은 보고서와 `results/test/` 참고.

## 데이터셋

| | 학습 | 테스트 |
|---|---|---|
| 영상 수 | squat 6, jumping jack 6, lunge 8 | squat 4, jumping jack 6, lunge 4 |
| 30프레임 창 | 300 / 233 / 544 | 115 / 262 / 134 |
| 목록 | `data/dataset_info/videos.csv` | `data/dataset_info/test_videos.csv` |

- 출처: YouTube 운동 시범 영상. 학습과 테스트는 **채널과 사람이 겹치지 않습니다.**
- 선정 기준: 한 사람, 머리부터 발끝까지 화면 안, 자막이 몸을 가리지 않음, 고정 카메라
- **운동 구간 자동 추출** (`fp1_collect_keypoints.py`): 전신이 화면 안에 있고(관절 13개 좌표가 화면 안), 실제로 움직이며(무릎/팔 각도의 2초 이동 표준편차), 동작이 충분히 깊은(무릎 각도 변화 ≥55°, 최저 ≤110°) 구간만 사용. 구간과 이유는 csv에 기록.
- **원본 영상은 저장소에 없습니다** (수업 규칙). `data/full_keypoints/`(영상 전체 키포인트)와 `data/raw_keypoints/`(운동 구간만)를 제공합니다.

## 재현 방법

```bash
conda env create -f environment.yml
conda activate ai_ml_final

# 1. (선택) 영상 다운로드 + 키포인트 추출. full_keypoints가 있으면 생략 가능
python scripts/fp1_collect_keypoints.py --split train --stage extract
python scripts/fp1_collect_keypoints.py --split test  --stage extract
# 2. 운동 구간 추출 → data/raw_keypoints/, data/test_keypoints/
python scripts/fp1_collect_keypoints.py --split train --stage segment
python scripts/fp1_collect_keypoints.py --split test  --stage segment

# 3. 수업 베이스라인 (제공 코드 그대로)
python scripts/p2_create_dataset.py
python scripts/p3_train_mlp.py

# 4. 실험 (교차검증)
python scripts/fp2_baseline_eval.py        # 베이스라인 시드 3개
python scripts/fp3_feature_experiment.py   # 입력 특징 비교 (A~D)
python scripts/fp4_lstm_experiment.py      # LSTM
python scripts/fp5_mirror_experiment.py    # 좌우 반전 증강

# 5. 최종 모델 학습 + 테스트
python scripts/fp6_train_final.py
python scripts/fp8_test_eval.py

# 6. 영상 예측 (라벨 오버레이 영상 생성)
python scripts/fp7_predict_video.py --video my_video.mp4 --label squat
python scripts/fp9_make_demo.py            # 데모 영상 (test_videos 필요)
```

이 저장소의 파일만으로 2~5단계를 다시 실행하면 같은 숫자가 나오는 것을 확인했습니다 (CPU, PyTorch 2.14.1).

## 폴더 구조

```
scripts/
  p2_create_dataset.py, p3_train_mlp.py   수업 제공 코드 (수정 없음)
  fp1_collect_keypoints.py   다운로드·키포인트 추출·운동 구간 자동 추출
  fp2_baseline_eval.py       베이스라인 시드 3개 평가
  fp3_feature_experiment.py  입력 특징 비교 (원래 좌표 / 방향 정규화 / 관절 각도 / 결합)
  fp4_lstm_experiment.py     LSTM 비교
  fp5_mirror_experiment.py   좌우 반전 증강
  fp6_train_final.py         최종 모델 학습
  fp7_predict_video.py       영상 예측 + 라벨·확률·스켈레톤 오버레이
  fp8_test_eval.py           테스트 세트 평가
  fp9_make_demo.py           데모 영상 제작
utils/viser_test.py          수업 제공 (스켈레톤 연결 정보)
data/                        키포인트와 데이터셋 정보 (원본 영상 없음)
checkpoints/                 final_mlp.pth (최종), best_mlp.pth (수업 베이스라인)
results/                     실험별 summary.json, 그림, 영상별 정확도
```

## 전처리 정의

- **방향 정규화** (`fp3.f_orient`): 골반 중심을 원점으로 옮기고, 30프레임 평균 왼골반→오른골반 벡터가 +x축을 향하도록 수직축(y) 기준으로 회전
- **좌우 반전** (`fp5.mirror`): x좌표 부호 반전 + 왼쪽/오른쪽 관절 번호 교환. 학습 데이터에만 적용
- **예측 시 상태** (`fp7`): 최근 10개 창 확률 평균. 움직임 < 0.003 m/frame이면 `NO ACTION`, 최대 확률 < 0.6이면 `UNCERTAIN`
