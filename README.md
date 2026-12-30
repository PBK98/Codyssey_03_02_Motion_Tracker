# 3-2 모션 추적기

웹캠이나 동영상 파일에서 움직임을 찾고 중심점 거리로 ID를 연결합니다. ORB 특징점으로 지정 물체를 재인식합니다.

## 설치 및 실행

Python 3.10 이상을 사용합니다. 프로젝트 루트에서 실행합니다.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

```sh
python -m src.benchmark
python -m src.main outputs/demo.mp4 --target outputs/target.png --headless
python -m src.main webcam --target /path/to/object.jpg --rate 0.001
```

`q` 종료, `p` 일시정지, `s` 스냅샷입니다. `--headless`는 영상과 프레임별 ID를 파일로 남깁니다.

## 실험 결과와 한계

합성 영상은 조건별 단일 10회, 교차 10회, 정지 5회, 조명 변화 5회로 구성했습니다. 각 영상은 10 FPS, 24초입니다. 정답 상자와 검출 상자를 IoU 0.3 이상으로 대응한 뒤 5프레임 연속 ID 전환과 10프레임 연속 미검출을 셌습니다. 교차 시 중첩 50% 이상 119프레임은 집계에서 제외했습니다.

| MOG2 학습률 | 단일 전환/실패 | 교차 전환/실패 | 정지 전환/실패 | 조명 전환/실패 |
|---|---:|---:|---:|---:|
| 0.001 | 0/0 | 20/9 | 0/0 | 3/5 |
| 0.01 | 0/10 | 10/37 | 0/5 | 0/5 |
| 0.05 | 0/10 | 0/40 | 0/5 | 0/5 |

빠른 학습률은 전경도 배경으로 빠르게 흡수했습니다. 0.05의 교차 ID 전환 0건은 미검출 40건과 함께 읽어야 합니다. 0.001에서도 교차 후 이전 위치에 가까운 다른 개체가 대응되면 ID가 뒤바뀌었습니다. ORB 매칭률은 기준 특징점 775개 대비 정면 99.5%, 30도 55.4%, 60도 55.4%, 30% 가림 62.5%, 50% 가림 34.8%였습니다. 더 다양한 외형을 학습한 재식별 모델은 위치가 모호할 때 추가 정보가 될 수 있습니다.

[추적 평가](outputs/benchmark.csv) · [ORB 평가](outputs/features.csv). 수치는 합성 영상 자동 집계입니다. 실제 대상 영상과 수동 관찰 결과는 `data/manual_observations.csv`에 기록할 수 있습니다.

[학습 노트](doc/학습_가이드.md) · [교차 검증 기록](PROJECT_REVIEW.md)
