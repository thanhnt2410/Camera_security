"""
sort_tracker.py
---------------
Simplified SORT (Simple Online and Realtime Tracking) implementation.
Uses Kalman Filter + Hungarian Algorithm for multi-object tracking.
No external dependencies beyond numpy and scipy.

Reference: Bewley et al., 2016 - "Simple Online and Realtime Tracking"
"""

import numpy as np
from scipy.optimize import linear_sum_assignment


# ─────────────────────────────────────────────────────────────────────────────
# KALMAN FILTER for bounding box state [x, y, w, h, vx, vy, vw, vh]
# ─────────────────────────────────────────────────────────────────────────────
class KalmanBoxTracker:
    """
    Tracks a single bounding box using a Kalman Filter.
    State vector: [x_center, y_center, width, height, vx, vy, vw, vh]
    """
    _count = 0

    def __init__(self, bbox: np.ndarray):
        """
        bbox: [x1, y1, x2, y2]
        """
        KalmanBoxTracker._count += 1
        self.id = KalmanBoxTracker._count
        self.hits = 1
        self.hit_streak = 1
        self.age = 0
        self.time_since_update = 0

        # State: [cx, cy, w, h,  vcx, vcy, vw, vh]
        cx, cy, w, h = self._xyxy_to_cxcywh(bbox)

        # State transition matrix (constant velocity model)
        self.F = np.eye(8)
        for i in range(4):
            self.F[i, i + 4] = 1.0

        # Measurement matrix (we observe cx, cy, w, h only)
        self.H = np.zeros((4, 8))
        self.H[:4, :4] = np.eye(4)

        # Measurement noise
        self.R = np.eye(4)
        self.R[2:, 2:] *= 10.0

        # Process noise
        self.Q = np.eye(8)
        self.Q[4:, 4:] *= 0.01

        # Covariance
        self.P = np.eye(8)
        self.P[4:, 4:] *= 1000.0
        self.P *= 10.0

        # State
        self.x = np.zeros((8, 1))
        self.x[:4, 0] = [cx, cy, w, h]

    # ── Kalman predict / update ───────────────────────────────────────────

    def predict(self) -> np.ndarray:
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        self.age += 1
        self.time_since_update += 1
        self.hit_streak = 0 if self.time_since_update > 1 else self.hit_streak
        return self._cxcywh_to_xyxy(self.x[:4, 0])

    def update(self, bbox: np.ndarray):
        cx, cy, w, h = self._xyxy_to_cxcywh(bbox)
        z = np.array([[cx], [cy], [w], [h]])

        # Innovation
        y = z - self.H @ self.x
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)

        self.x = self.x + K @ y
        self.P = (np.eye(8) - K @ self.H) @ self.P

        self.time_since_update = 0
        self.hits += 1
        self.hit_streak += 1

    def get_state(self) -> np.ndarray:
        return self._cxcywh_to_xyxy(self.x[:4, 0])

    # ── Coordinate helpers ────────────────────────────────────────────────

    @staticmethod
    def _xyxy_to_cxcywh(bbox):
        x1, y1, x2, y2 = bbox
        return (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1

    @staticmethod
    def _cxcywh_to_xyxy(state):
        cx, cy, w, h = state
        return np.array([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2])


# ─────────────────────────────────────────────────────────────────────────────
# IoU helper
# ─────────────────────────────────────────────────────────────────────────────
def _iou(bb1: np.ndarray, bb2: np.ndarray) -> float:
    x1 = max(bb1[0], bb2[0])
    y1 = max(bb1[1], bb2[1])
    x2 = min(bb1[2], bb2[2])
    y2 = min(bb1[3], bb2[3])

    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter == 0:
        return 0.0

    a1 = (bb1[2] - bb1[0]) * (bb1[3] - bb1[1])
    a2 = (bb2[2] - bb2[0]) * (bb2[3] - bb2[1])
    return inter / (a1 + a2 - inter)


# ─────────────────────────────────────────────────────────────────────────────
# SORT TRACKER
# ─────────────────────────────────────────────────────────────────────────────
class SORTTracker:
    """
    Manages multiple KalmanBoxTrackers.

    Parameters
    ----------
    max_age        : frames a track survives without being matched
    min_hits       : minimum detections before a track is considered confirmed
    iou_threshold  : minimum IoU to associate detection with track
    """

    def __init__(self, max_age: int = 30, min_hits: int = 2, iou_threshold: float = 0.25):
        self.max_age = max_age
        self.min_hits = min_hits
        self.iou_threshold = iou_threshold
        self.trackers: list[KalmanBoxTracker] = []
        KalmanBoxTracker._count = 0   # reset on new tracker instance

    def reset(self):
        self.trackers = []
        KalmanBoxTracker._count = 0

    def update(self, detections: np.ndarray) -> np.ndarray:
        """
        Parameters
        ----------
        detections : np.ndarray shape (N, 4) of [x1, y1, x2, y2]
                     Pass empty array if no detections this frame.

        Returns
        -------
        np.ndarray shape (M, 5) of [x1, y1, x2, y2, track_id]
        Only returns tracks that are confirmed (hits >= min_hits)
        OR recently updated (time_since_update == 0).
        """
        # ── Predict all trackers ────────────────────────────────────────
        predicted = np.zeros((len(self.trackers), 4))
        to_del = []
        for i, trk in enumerate(self.trackers):
            p = trk.predict()
            if np.any(np.isnan(p)):
                to_del.append(i)
            else:
                predicted[i] = p

        for i in reversed(to_del):
            self.trackers.pop(i)

        if len(to_del):
            predicted = np.delete(predicted, to_del, axis=0)

        # ── Hungarian matching ───────────────────────────────────────────
        matched, unmatched_dets, unmatched_trks = self._associate(
            detections, predicted
        )

        # Update matched trackers
        for d_idx, t_idx in matched:
            self.trackers[t_idx].update(detections[d_idx])

        # Create new trackers for unmatched detections
        for d_idx in unmatched_dets:
            self.trackers.append(KalmanBoxTracker(detections[d_idx]))

        # ── Collect results & prune dead tracks ─────────────────────────
        results = []
        alive = []
        for trk in self.trackers:
            if trk.time_since_update <= self.max_age:
                alive.append(trk)
                if trk.time_since_update == 0 or trk.hits >= self.min_hits:
                    state = trk.get_state()
                    results.append([*state, trk.id])

        self.trackers = alive

        return np.array(results, dtype=np.float32) if results else np.empty((0, 5))

    # ── Private ──────────────────────────────────────────────────────────

    def _associate(self, dets, preds):
        """
        Returns matched pairs, unmatched detection indices, unmatched tracker indices.
        """
        if len(preds) == 0:
            return [], list(range(len(dets))), []
        if len(dets) == 0:
            return [], [], list(range(len(preds)))

        # Build IoU cost matrix
        iou_matrix = np.zeros((len(dets), len(preds)))
        for d, det in enumerate(dets):
            for t, pred in enumerate(preds):
                iou_matrix[d, t] = _iou(det, pred)

        # Hungarian algorithm (minimise cost = maximise IoU)
        row_ind, col_ind = linear_sum_assignment(-iou_matrix)

        matched, unmatched_dets, unmatched_trks = [], [], []

        for d in range(len(dets)):
            if d not in row_ind:
                unmatched_dets.append(d)

        for t in range(len(preds)):
            if t not in col_ind:
                unmatched_trks.append(t)

        for r, c in zip(row_ind, col_ind):
            if iou_matrix[r, c] < self.iou_threshold:
                unmatched_dets.append(r)
                unmatched_trks.append(c)
            else:
                matched.append((r, c))

        return matched, unmatched_dets, unmatched_trks