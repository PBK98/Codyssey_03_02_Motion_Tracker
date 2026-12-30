"""30개의 합성 상황에서 ID 유지와 미검출을 평가한다."""
import csv
from pathlib import Path

import cv2
import numpy as np

from .tracker import Tracker


def clip(condition, trial):
    """프레임과 가려진 비율을 알 수 있는 정답 상자를 생성한다."""
    rng = np.random.default_rng(42+trial)
    base = rng.integers(35, 55, (180, 280, 3), dtype=np.uint8)
    colors = [(210, 150, 60), (60, 180, 220)]
    for i in range(240):
        frame = base.copy()
        if condition == 'lighting' and 120 <= i < 170:
            frame = np.minimum(frame.astype(np.uint16)+80, 255).astype(np.uint8)
        boxes = []
        if i >= 15:
            t = i-15
            if condition == 'stop':
                t = t if t < 65 else max(65, t-70)
            # Keep moving by reflecting at either endpoint.
            distance = t*(.93+trial*.037) % 408
            x = 16+int(min(distance, 408-distance))
            y = 65+trial%5
            boxes.append((x, y, 28, 27))
            if condition == 'cross':
                boxes.append((260-x, y+trial%7, 28, 27))
            for (bx, by, w, h), color in zip(boxes, colors):
                cv2.rectangle(frame, (bx, by), (bx+w-1, by+h-1), color, -1)
        yield frame, boxes


def intersection(a, b):
    """두 상자의 교차 영역 면적."""
    x, y, w, h = a
    u, v, p, q = b
    return max(0, min(x+w, u+p)-max(x, u))*max(0, min(y+h, v+q)-max(y, v))


def measure(condition, trial, rate):
    """5프레임 이상 ID 전환과 10프레임 이상 미검출 구간을 센다."""
    detector = cv2.createBackgroundSubtractorMOG2(detectShadows=True)
    tracker = Tracker()
    kernel = np.ones((5, 5), np.uint8)
    previous = [None, None]
    candidate = [None, None]
    changed = [0, 0]
    missed = [0, 0]
    switches = failures = occlusion_frames = 0
    for index, (frame, truth) in enumerate(clip(condition, trial)):
        mask = np.uint8(detector.apply(frame, learningRate=rate) == 255)*255
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        tracked = tracker.update([cv2.boundingRect(c) for c in contours
                                  if index > 5 and cv2.contourArea(c) >= 300])
        if len(truth) == 2 and intersection(*truth) >= truth[0][2]*truth[0][3]/2:
            occlusion_frames += 1
            missed = [0, 0]
            changed = [0, 0]
            continue
        matches = sorted((-(overlap/(a[2]*a[3]+b[2]*b[3]-overlap)), i, tid)
                         for i, a in enumerate(truth) for tid, b in tracked
                         if (overlap := intersection(a, b)) > 0)
        chosen, used = {}, set()
        for score, i, tid in matches:
            if score > -.3:
                break
            if i not in chosen and tid not in used:
                chosen[i] = tid
                used.add(tid)
        for i in range(len(truth)):
            tid = chosen.get(i)
            if tid is None:
                changed[i] = 0
                missed[i] += 1
                failures += missed[i] == 10
                continue
            missed[i] = 0
            if previous[i] is None or tid == previous[i]:
                previous[i] = tid
                changed[i] = 0
            else:
                changed[i] = changed[i]+1 if tid == candidate[i] else 1
                candidate[i] = tid
                if changed[i] == 5:
                    switches += 1
                    previous[i] = tid
                    changed[i] = 0
    return switches, failures, occlusion_frames


def main():
    """세 학습률의 반복 측정과 예제 영상·ORB 표적을 저장한다."""
    out = Path('outputs')
    out.mkdir(exist_ok=True)
    with (out/'benchmark.csv').open('w', newline='') as file:
        rows = csv.writer(file)
        rows.writerow(['learning_rate', 'condition', 'trial', 'id_switch', 'failure', 'excluded_frames'])
        for rate in (.001, .01, .05):
            for condition, count in [('single', 10), ('cross', 10), ('stop', 5), ('lighting', 5)]:
                for trial in range(count):
                    rows.writerow([rate, condition, trial+1, *measure(condition, trial, rate)])
    writer = cv2.VideoWriter(str(out/'demo.mp4'), cv2.VideoWriter_fourcc(*'mp4v'), 10, (280, 180))
    if not writer.isOpened():
        raise RuntimeError('데모 영상을 기록할 수 없습니다.')
    try:
        for frame, _ in clip('cross', 4):
            writer.write(frame)
    finally:
        writer.release()
    rng = np.random.default_rng(3)
    marker = np.full((240, 240), 230, np.uint8)
    for _ in range(65):
        x, y = rng.integers(15, 225, size=2)
        cv2.circle(marker, (int(x), int(y)), int(rng.integers(2, 8)), int(rng.integers(0, 160)), -1)
    cv2.putText(marker, 'ORB', (60, 125), 0, 1.5, 0, 3)
    cv2.imwrite(str(out/'target.png'), marker)


if __name__ == '__main__':
    main()
