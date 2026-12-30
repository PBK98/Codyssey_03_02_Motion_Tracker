"""거리 기반 일대일 객체 추적."""
from collections import deque
from dataclasses import dataclass, field
from math import dist


@dataclass
class Track:
    """ID의 마지막 중심점, 미검출 프레임 수, 궤적."""
    center: tuple
    missed: int = 0
    history: deque = field(default_factory=lambda: deque(maxlen=50))


class Tracker:
    """검출 중심점을 연결하고 만료된 ID를 폐기한다."""

    def __init__(self, max_distance=45, max_missed=12):
        self.tracks = {}
        self.next_id = 0
        self.max_distance = max_distance
        self.max_missed = max_missed

    def update(self, boxes):
        """이번 프레임 관찰별 (ID, 경계 상자) 목록을 반환한다."""
        centers = [(x+w//2, y+h//2) for x, y, w, h in boxes]
        candidates = sorted((dist(track.center, center), tid, i)
                            for tid, track in self.tracks.items() for i, center in enumerate(centers))
        used, assigned = set(), {}
        for distance, tid, i in candidates:
            if distance > self.max_distance:
                break
            if tid not in used and i not in assigned:
                used.add(tid)
                assigned[i] = tid
        for tid in self.tracks.keys()-used:
            self.tracks[tid].missed += 1
            if self.tracks[tid].missed > self.max_missed:
                del self.tracks[tid]
        for i, center in enumerate(centers):
            if i not in assigned:
                assigned[i] = self.next_id
                self.tracks[self.next_id] = Track(center)
                self.next_id += 1
            track = self.tracks[assigned[i]]
            track.missed = 0
            track.center = center
            track.history.append(center)
        return [(assigned[i], box) for i, box in enumerate(boxes)]
