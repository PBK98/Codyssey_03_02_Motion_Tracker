"""MOG2 모션 감지, 중심점 추적, ORB 재인식."""
import argparse
import csv
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from .tracker import Tracker


class Target:
    """ORB 거리비 검사 후 호모그래피 인라이어로 재인식한다."""

    def __init__(self, image):
        self.orb = cv2.ORB_create(nfeatures=1200)
        self.points, self.desc = self.orb.detectAndCompute(image, None)
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
        if self.desc is None:
            raise ValueError('대상 이미지에서 ORB 특징점을 찾을 수 없습니다.')

    def match(self, image):
        """특징점 수, 매칭 수, 기하학적 인라이어 수를 반환한다."""
        points, desc = self.orb.detectAndCompute(image, None)
        pairs = self.matcher.knnMatch(self.desc, desc, k=2) if desc is not None else []
        matches = [p[0] for p in pairs if len(p) == 2 and p[0].distance < .75*p[1].distance]
        inliers = 0
        if len(matches) >= 4:
            source = np.float32([self.points[m.queryIdx].pt for m in matches])
            dest = np.float32([points[m.trainIdx].pt for m in matches])
            _, mask = cv2.findHomography(source, dest, cv2.RANSAC, 4)
            if mask is not None:
                inliers = int(mask.sum())
        return len(points), len(matches), inliers


def evaluate_features(image, target, output):
    """정면, 회전 두 각도, 가림 두 비율에서 매칭을 평가한다."""
    h, w = image.shape[:2]
    variants = [('front', image)]
    for angle in (30, 60):
        matrix = cv2.getRotationMatrix2D((w/2, h/2), angle, 1)
        variants.append((f'rotation_{angle}', cv2.warpAffine(image, matrix, (w, h))))
    for fraction in (.3, .5):
        sample = image.copy()
        sample[:, :int(w*fraction)] = 0
        variants.append((f'occlusion_{fraction:.0%}', sample))
    with output.open('w', newline='') as file:
        rows = csv.writer(file)
        rows.writerow(['condition', 'features', 'matches', 'inliers', 'match_rate'])
        for name, sample in variants:
            count, matches, inliers = target.match(sample)
            rows.writerow([name, count, matches, inliers, matches/len(target.points)])


def main():
    """실시간 화면과 평가용 영상 및 프레임별 ID를 저장한다."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', help='영상 경로 또는 webcam')
    parser.add_argument('--target')
    parser.add_argument('--rate', type=float, default=.01)
    parser.add_argument('--headless', action='store_true')
    parser.add_argument('--out', type=Path, default=Path('outputs'))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    target = None
    if args.target:
        image = cv2.imread(args.target, cv2.IMREAD_GRAYSCALE)
        if image is None:
            parser.error('대상 이미지 경로를 확인하세요.')
        target = Target(image)
        evaluate_features(image, target, args.out/'features.csv')
    cap = cv2.VideoCapture(0 if args.source == 'webcam' else args.source)
    if not cap.isOpened():
        parser.error('영상 입력을 열 수 없습니다.')
    background = cv2.createBackgroundSubtractorMOG2(detectShadows=True)
    tracker = Tracker()
    kernel = np.ones((5, 5), np.uint8)
    video = None
    paused = False
    index = 0
    try:
        with (args.out/'tracks.csv').open('w', newline='') as file:
            rows = csv.writer(file)
            rows.writerow(['frame', 'id', 'x', 'y', 'width', 'height'])
            while True:
                if not paused:
                    start = perf_counter()
                    ok, frame = cap.read()
                    if not ok:
                        break
                    found = target is not None and target.match(frame)[2] >= 8
                    mask = np.uint8(background.apply(frame, learningRate=args.rate) == 255)*255
                    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
                    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
                    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    boxes = [cv2.boundingRect(c) for c in contours if cv2.contourArea(c) >= 300]
                    for tid, (x, y, w, h) in tracker.update(boxes if index > 5 else []):
                        rows.writerow([index, tid, x, y, w, h])
                        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 240, 0), 2)
                        cv2.putText(frame, str(tid), (x, max(18, y)), 0, .6, (0, 240, 0), 2)
                        cv2.polylines(frame, [np.array(tracker.tracks[tid].history, np.int32)],
                                      False, (0, 240, 0), 2)
                    cv2.putText(frame, f'{1/(perf_counter()-start):.1f} FPS', (8, 24), 0, .65, (0, 255, 255), 2)
                    if found:
                        cv2.putText(frame, 'TARGET DETECTED', (8, 49), 0, .65, (0, 255, 255), 2)
                    if video is None:
                        fps = cap.get(cv2.CAP_PROP_FPS)
                        video = cv2.VideoWriter(str(args.out/'tracked.mp4'), cv2.VideoWriter_fourcc(*'mp4v'),
                                                fps if fps > 0 else 30, frame.shape[1::-1])
                        if not video.isOpened():
                            raise RuntimeError('결과 영상 저장을 시작할 수 없습니다.')
                    video.write(frame)
                    index += 1
                if not args.headless:
                    cv2.imshow('Motion Tracker', frame)
                    key = cv2.waitKey(1) & 255
                    if key == ord('q'):
                        break
                    if key == ord('p'):
                        paused = not paused
                    if key == ord('s'):
                        cv2.imwrite(str(args.out/f'frame_{index-1}.png'), frame)
    finally:
        cap.release()
        if video is not None:
            video.release()
        if not args.headless:
            cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
