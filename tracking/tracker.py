"""
Tracking pipeline for C. elegans L1 motility analysis.

Provides detection parsing, nearest-neighbour Hungarian assignment, and
occlusion detection for multi-frame larval tracking.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import linear_sum_assignment

from tracking.skeletonizer import skeletonize_mask, skeletonize_instance


# ---------------------------------------------------------------------------
# Detection dict type alias (for documentation purposes)
# ---------------------------------------------------------------------------
# Each detection is a plain dict with keys:
#   label      : int             — original label value from labels array
#   cx         : float           — centroid column (x) in frame coordinates
#   cy         : float           — centroid row (y) in frame coordinates
#   area       : int             — number of foreground pixels
#   skeleton   : NDArray[intp]   — ordered (row, col) coords, shape [N, 2]
#   arc_length : float           — skeleton arc length in pixels
#   tips       : tuple           — (tip0, tip1) each shape [2] or None
Detection = dict


class DetectionParser:
    """
    Parse a frame's mask and labels arrays into a list of detection dicts.

    For each non-zero label in *labels*, extracts the corresponding instance
    mask, computes centroid and area from pixel counts, and skeletonizes the
    instance using ``skeletonize_mask``.

    Parameters
    ----------
    larva_label : int, optional
        Label value that identifies larvae (default 2). Only instances with
        this label value in the *labels* array will be parsed. Pass ``None``
        to parse all non-zero labels regardless of class.
    """

    def __init__(self, larva_label: Optional[int] = 2) -> None:
        """
        Initialise the parser.

        Parameters
        ----------
        larva_label : int or None
            If provided, only labels whose value equals *larva_label* are
            parsed. Pass ``None`` to parse every non-zero label.
        """
        self.larva_label = larva_label

    def parse_frame(
        self,
        mask: NDArray,
        labels: NDArray[np.intp],
    ) -> list[Detection]:
        """
        Convert a mask/labels frame pair into a list of detection dicts.

        Each non-zero label in *labels* (filtered by ``larva_label`` if set)
        is converted to one detection dict containing:

        - ``label``      : int   — label index from the *labels* array
        - ``cx``         : float — centroid x (column) in frame coordinates
        - ``cy``         : float — centroid y (row) in frame coordinates
        - ``area``       : int   — foreground pixel count for this instance
        - ``skeleton``   : NDArray[np.intp], shape [N, 2]
                           Ordered (row, col) skeleton coordinates tip-to-tip.
        - ``arc_length`` : float — skeleton arc length in pixels
        - ``tips``       : tuple[Optional[NDArray], Optional[NDArray]]
                           (tip0, tip1), each a length-2 (row, col) array, or
                           ``(None, None)`` when the instance mask is empty.

        Parameters
        ----------
        mask : NDArray
            2-D binary segmentation array for the frame (non-zero = foreground).
            Shape (H, W).
        labels : NDArray[np.intp]
            2-D integer array of the same shape as *mask*. Each unique non-zero
            value identifies a distinct larval or embryo instance.

        Returns
        -------
        list[Detection]
            One dict per detected larval instance, in ascending label order.
            Empty list if no qualifying instances are found.
        """
        skel_results = skeletonize_mask(mask, labels)

        unique_labels = np.unique(labels)
        unique_labels = unique_labels[unique_labels > 0]

        if self.larva_label is not None:
            unique_labels = unique_labels[unique_labels == self.larva_label]

        detections: list[Detection] = []
        for lbl in unique_labels:
            instance_pixels = np.argwhere((labels == lbl) & (mask > 0))
            if instance_pixels.size == 0:
                continue

            area = int(instance_pixels.shape[0])
            cy = float(instance_pixels[:, 0].mean())
            cx = float(instance_pixels[:, 1].mean())

            skel = skel_results.get(int(lbl), {
                'coords': np.empty((0, 2), dtype=np.intp),
                'arc_length': 0.0,
                'tips': (None, None),
            })

            row_min = int(instance_pixels[:, 0].min())
            row_max = int(instance_pixels[:, 0].max())
            col_min = int(instance_pixels[:, 1].min())
            col_max = int(instance_pixels[:, 1].max())

            detections.append({
                'label': int(lbl),
                'cx': cx,
                'cy': cy,
                'area': area,
                'box': [float(col_min), float(row_min),
                        float(col_max + 1), float(row_max + 1)],
                'skeleton': skel['coords'],
                'arc_length': skel['arc_length'],
                'tips': skel['tips'],
            })

        return detections

    def parse_combined(
        self,
        emb_payload: dict,
        larv_payload: dict,
    ) -> list[Detection]:
        """Merge embryo and larval detector payloads into one detection list.

        Both payloads use the same JSON schema (``boxes``, ``labels``,
        ``masks``).  All label values are accepted from each payload so
        embryo and larval class IDs are both preserved.  Parsing is done
        with ``larva_label=None`` internally to avoid filtering by class.

        Parameters
        ----------
        emb_payload : dict
            JSON payload from the embryo detector for one frame.
        larv_payload : dict
            JSON payload from the larval detector for one frame.

        Returns
        -------
        list[Detection]
            Combined detection list, embryo detections first.
        """
        saved = self.larva_label
        self.larva_label = None
        emb_dets  = self.parse_frame_json(emb_payload)
        larv_dets = self.parse_frame_json(larv_payload)
        self.larva_label = saved
        return emb_dets + larv_dets

    def parse_frame_json(self, payload: dict) -> list[Detection]:
        """Convert a JSON mask payload into a list of detection dicts.

        Accepts the per-ROI JSON format written by the detection pipeline,
        where each instance has an RLE-encoded 80×80 binary mask and a
        full-frame bounding box. Centroids and skeleton coordinates are
        returned in full-frame pixel coordinates.

        Parameters
        ----------
        payload : dict
            JSON payload with keys:

            - ``'masks'``  : list of RLE dicts (``{'size': [H, W], 'counts': str}``)
            - ``'labels'`` : list of int class labels, one per instance
            - ``'boxes'``  : list of ``[x1, y1, x2, y2]`` bounding boxes in
              full-frame pixel coordinates, one per instance

        Returns
        -------
        list[Detection]
            One dict per detected larval instance, in input order.
            Empty list if no qualifying instances are found or payload is empty.
        """
        from tracking.detection import decode_masks_list  # avoid circular import at module level

        rles = payload.get('masks', [])
        class_labels = payload.get('labels', [])
        boxes = payload.get('boxes', [])

        if not rles:
            return []

        # Decode each mask individually so variable-size RLEs (embryo detector)
        # and fixed-size RLEs (larval detector) are both handled correctly.
        masks: list[NDArray] = decode_masks_list(rles)

        detections: list[Detection] = []
        for i, cls_label in enumerate(class_labels):
            if self.larva_label is not None and cls_label != self.larva_label:
                continue

            binary_mask: NDArray = masks[i]  # (H_i, W_i)
            box = boxes[i]  # [x1, y1, x2, y2]
            x1, y1 = int(box[0]), int(box[1])

            instance_pixels = np.argwhere(binary_mask > 0)
            if instance_pixels.size == 0:
                continue

            area = int(instance_pixels.shape[0])
            # Convert from ROI-relative to full-frame coordinates
            cy = float(instance_pixels[:, 0].mean()) + y1
            cx = float(instance_pixels[:, 1].mean()) + x1

            coords, arc_length, tips = skeletonize_instance(binary_mask)

            # Offset skeleton coords from ROI to full-frame
            if coords.shape[0] > 0:
                coords = coords + np.array([y1, x1], dtype=np.intp)
            if tips[0] is not None:
                tips = (tips[0] + np.array([y1, x1], dtype=np.intp),
                        tips[1] + np.array([y1, x1], dtype=np.intp))

            detections.append({
                'label': int(cls_label),
                'cx': cx,
                'cy': cy,
                'box': [float(box[0]), float(box[1]), float(box[2]), float(box[3])],
                'area': area,
                'skeleton': coords,
                'arc_length': arc_length,
                'tips': tips,
            })

        return detections


def overlap_area(box_a: list, box_b: list) -> float:
    """Return the intersection area of two [x1, y1, x2, y2] boxes."""
    x_overlap = max(0.0, min(box_a[2], box_b[2]) - max(box_a[0], box_b[0]))
    y_overlap = max(0.0, min(box_a[3], box_b[3]) - max(box_a[1], box_b[1]))
    return x_overlap * y_overlap


# ---------------------------------------------------------------------------
# Track — single-target state container (no Kalman filter)
# ---------------------------------------------------------------------------

@dataclass
class Track:
    """
    State container for one tracked target.

    Stores the last known centroid position and book-keeping fields used by
    :class:`Tracker`: miss counter, confirmation hit count, occlusion flag,
    and a rolling area history for collision detection.

    Parameters
    ----------
    track_id : int
        Unique identifier assigned by :class:`Tracker`.
    cx : float
        Most recent centroid x (column) in pixels.
    cy : float
        Most recent centroid y (row) in pixels.
    missed : int
        Number of consecutive frames without a matched detection.
    hits : int
        Consecutive matched frames since spawning; used to gate tentative tracks.
    occluded : bool
        True when this track is currently inside a merged-blob occlusion.
    area_history : deque[int]
        Recent detection areas used to compute the rolling mean.
    """

    track_id: int
    cx: float
    cy: float
    box: list   # last known [x1, y1, x2, y2] in full-frame pixels
    missed: int = 0
    occluded_missed: int = 0
    hits: int = 1
    occluded: bool = False
    area_history: deque = field(default_factory=deque)

    @classmethod
    def from_detection(
        cls,
        track_id: int,
        detection: Detection,
        area_history_len: int,
    ) -> "Track":
        """
        Initialise a new track from the first detection.

        Parameters
        ----------
        track_id : int
            Unique identifier for this track.
        detection : Detection
            The spawning detection dict.
        area_history_len : int
            Maximum number of area samples to retain.

        Returns
        -------
        Track
        """
        ah: deque = deque([detection["area"]], maxlen=area_history_len)
        return cls(
            track_id=track_id,
            cx=detection["cx"],
            cy=detection["cy"],
            box=list(detection.get("box", [0.0, 0.0, 0.0, 0.0])),
            missed=0,
            hits=1,
            occluded=False,
            area_history=ah,
        )

    @property
    def position(self) -> NDArray[np.float64]:
        """Last known position as a (2,) array [cx, cy]."""
        return np.array([self.cx, self.cy], dtype=np.float64)

    @property
    def mean_area(self) -> float:
        """Rolling mean detection area (0.0 if history is empty)."""
        return float(np.mean(self.area_history)) if self.area_history else 0.0

    def absorb_detection(self, detection: Detection) -> None:
        """
        Incorporate a matched detection into the track state.

        Updates the stored position and box, resets the miss counter and
        occlusion flag, increments the hit counter, and appends the new
        area to the rolling history.

        Parameters
        ----------
        detection : Detection
            Matched detection dict for the current frame.
        """
        self.cx = detection["cx"]
        self.cy = detection["cy"]
        self.box = list(detection.get("box", self.box))
        self.missed = 0
        self.occluded_missed = 0
        self.hits += 1
        self.occluded = False
        self.area_history.append(detection["area"])


# ---------------------------------------------------------------------------
# Tracker — multi-target manager
# ---------------------------------------------------------------------------

class Tracker:
    """
    Multi-target tracker using Hungarian assignment on last-known centroid
    positions.

    At each frame :meth:`update` is called with a list of :class:`Detection`
    dicts. Each existing track is matched to the nearest detection within
    ``max_dist`` pixels of its last known position (no velocity prediction).
    This is robust when worm speed is low relative to inter-worm spacing,
    as at 5 s/frame the displacement is small compared to the ~730 px mean
    worm separation.

    Parameters
    ----------
    max_dist : float
        Maximum Euclidean distance (pixels) for a valid track–detection
        assignment.
    max_missed : int
        Tracks that miss more than this many consecutive frames are pruned.
    min_hits : int
        Consecutive matched frames required before a new track is emitted
        in trajectory output.  Tentative tracks (hits < min_hits) are pruned
        immediately on the first missed frame.
    area_ratio : float
        If a matched detection area exceeds ``area_ratio × track mean area``,
        a collision is inferred for nearby unmatched tracks.
    dt : float
        Frame-to-frame time step in seconds (used only for speed computation).
    area_history_len : int
        Number of recent frames used to compute the rolling mean area.
    """

    def __init__(
        self,
        max_dist: float = 80.0,
        max_missed: int = 10,
        min_hits: int = 3,
        area_ratio: float = 1.5,
        dt: float = 1.0,
        area_history_len: int = 10,
        area_weight: float = 0.0,
    ) -> None:
        """
        Initialise the tracker with tunable hyper-parameters.

        Parameters
        ----------
        max_dist : float
            Assignment gate in pixels.  At ~0.67 µm/px and 5 s/frame this
            covers ~500 µm/min top worm speed.  Default 80.
        max_missed : int
            Consecutive missed frames before a non-occluded confirmed track is
            pruned.  Occluded tracks tolerate up to ``3 × max_missed``
            consecutive occluded-missed frames.  Default 10.
        min_hits : int
            Frames required to confirm a new track.  Default 3.
        area_ratio : float
            Occlusion area-size sensitivity.  Default 1.5.
        dt : float
            Frame time step in seconds.  Default 1.0.
        area_history_len : int
            Rolling area window length (frames).  Default 10.
        area_weight : float
            Weight applied to the area-similarity penalty in the assignment
            cost matrix.  0.0 (default) disables the penalty.
        """
        self.max_dist = max_dist
        self.max_missed = max_missed
        self.min_hits = min_hits
        self.area_ratio = area_ratio
        self.dt = dt
        self.area_history_len = area_history_len
        self.area_weight = area_weight

        self.tracks: list[Track] = []
        self._next_id: int = 0

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _spawn(self, detection: Detection) -> Track:
        """
        Create a new track from an unmatched detection and register it.

        Parameters
        ----------
        detection : Detection
            The unmatched detection dict that spawns the new track.

        Returns
        -------
        Track
        """
        t = Track.from_detection(
            track_id=self._next_id,
            detection=detection,
            area_history_len=self.area_history_len,
        )
        self._next_id += 1
        return t

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def initialize(
        self,
        frame_idx: int,
        detections: list[Detection],
        timestamp: Optional[float] = None,
    ) -> list[dict]:
        """Seed the tracker with all organisms visible at frame 0.

        Spawns one confirmed track per detection, bypassing the ``min_hits``
        tentative gate so every detection is immediately emitted in output.
        Should be called **once** before the main :meth:`update` loop.

        Parameters
        ----------
        frame_idx : int
            Index of the initialization frame (typically 0).
        detections : list[Detection]
            All detections from the initialization frame (embryo + larval).
        timestamp : float, optional
            Wall-clock time in seconds; defaults to ``frame_idx × dt``.

        Returns
        -------
        list[dict]
            Trajectory rows for the initialization frame (speed = 0 for all).
        """
        if timestamp is None:
            timestamp = float(frame_idx) * self.dt

        _empty_skel = np.empty((0, 2), dtype=np.intp)
        trajectory_rows: list[dict] = []
        for det in detections:
            t = self._spawn(det)
            t.hits = self.min_hits  # mark confirmed immediately
            self.tracks.append(t)
            trajectory_rows.append({
                "track_id":   t.track_id,
                "frame_idx":  frame_idx,
                "timestamp":  timestamp,
                "cx":         t.cx,
                "cy":         t.cy,
                "speed":      0.0,
                "occluded":   False,
                "skeleton":   det.get("skeleton", _empty_skel),
                "arc_length": det.get("arc_length", 0.0),
                "tips":       det.get("tips", (None, None)),
            })
        return trajectory_rows

    def update(
        self,
        frame_idx: int,
        detections: list[Detection],
        timestamp: Optional[float] = None,
    ) -> tuple[list[dict], list[dict]]:
        """
        Process one frame of detections.

        Steps performed:

        1. **Cost matrix** — Euclidean distances between each track's last
           known position and each detection centroid.
        2. **Hungarian assignment** via ``linear_sum_assignment``; assignments
           beyond ``max_dist`` are gated out.
        3. **Update** matched tracks (position + area history).
        4. **Occlusion detection** — matched detections whose area exceeds
           ``area_ratio × track mean area`` flag nearby unmatched tracks.
        5. **Miss counter** incremented for unmatched tracks.
        6. **Prune** tracks: confirmed tracks exceeding ``max_missed`` are
           removed; tentative tracks (hits < min_hits) are removed on the
           first miss.
        7. **Spawn** new tracks for unmatched detections.
        8. **Trajectory rows** emitted for confirmed tracks only.

        Parameters
        ----------
        frame_idx : int
            Zero-based index of the current frame.
        detections : list[Detection]
            Detection dicts for the current frame.
        timestamp : float, optional
            Wall-clock time of the frame in seconds.

        Returns
        -------
        trajectory_rows : list[dict]
            One dict per confirmed active track.
        occlusion_rows : list[dict]
            One dict per collision event.
        """
        if timestamp is None:
            timestamp = float(frame_idx) * self.dt

        n_t = len(self.tracks)
        n_d = len(detections)

        matched_t: set[int] = set()
        matched_d: set[int] = set()
        matches: list[tuple[int, int]] = []

        # ------------------------------------------------------------------
        # Steps 1–2 — cost matrix + Hungarian assignment + gating
        # ------------------------------------------------------------------
        if n_t > 0 and n_d > 0:
            cost = np.array(
                [
                    [
                        -overlap_area(
                            self.tracks[i].box,
                            detections[j].get("box", [0.0, 0.0, 0.0, 0.0]),
                        )
                        for j in range(n_d)
                    ]
                    for i in range(n_t)
                ],
                dtype=np.float64,
            )
            row_ind, col_ind = linear_sum_assignment(cost)
            for r, c in zip(row_ind, col_ind):
                if cost[r, c] < 0.0:   # overlap > 0 → valid assignment
                    matches.append((r, c))
                    matched_t.add(r)
                    matched_d.add(c)

        unmatched_t: list[int] = [i for i in range(n_t) if i not in matched_t]
        unmatched_d: list[int] = [j for j in range(n_d) if j not in matched_d]

        # ------------------------------------------------------------------
        # Step 3 — update matched tracks
        # ------------------------------------------------------------------
        pre_update_mean_area: dict[int, float] = {
            r: self.tracks[r].mean_area for r, _ in matches
        }
        track_id_to_det: dict[int, Detection] = {}
        prev_positions: dict[int, tuple[float, float]] = {
            self.tracks[r].track_id: (self.tracks[r].cx, self.tracks[r].cy)
            for r, _ in matches
        }
        for r, c in matches:
            track_id_to_det[self.tracks[r].track_id] = detections[c]
            self.tracks[r].absorb_detection(detections[c])

        # ------------------------------------------------------------------
        # Step 4 — occlusion detection
        # ------------------------------------------------------------------
        occlusion_rows: list[dict] = []
        for r, c in matches:
            track = self.tracks[r]
            det = detections[c]
            mean_area = pre_update_mean_area[r]
            if mean_area > 0.0 and det["area"] > self.area_ratio * mean_area:
                nearby: list[int] = [
                    ut
                    for ut in unmatched_t
                    if np.hypot(
                        self.tracks[ut].cx - det["cx"],
                        self.tracks[ut].cy - det["cy"],
                    ) <= self.max_dist
                ]
                if nearby:
                    involved_ids = [track.track_id] + [
                        self.tracks[ut].track_id for ut in nearby
                    ]
                    for ut in nearby:
                        self.tracks[ut].occluded = True
                    track.occluded = True
                    occlusion_rows.append({
                        "frame_idx": frame_idx,
                        "timestamp": timestamp,
                        "track_ids": involved_ids,
                        "cx": det["cx"],
                        "cy": det["cy"],
                    })

        # ------------------------------------------------------------------
        # Step 5b — occlusion detection for large *unmatched* detections.
        # A merged blob that was not assigned to any track should still flag
        # nearby tracks as occluded rather than letting their miss counters
        # climb toward pruning.
        # ------------------------------------------------------------------
        all_areas = [t.mean_area for t in self.tracks if t.mean_area > 0.0]
        median_area = float(np.median(all_areas)) if all_areas else 0.0
        for ud in unmatched_d:
            det = detections[ud]
            if median_area > 0.0 and det["area"] > self.area_ratio * median_area:
                nearby_i: list[int] = [
                    i for i, t in enumerate(self.tracks)
                    if np.hypot(
                        t.cx - det["cx"],
                        t.cy - det["cy"],
                    ) <= self.max_dist
                ]
                if len(nearby_i) >= 2:
                    for i in nearby_i:
                        self.tracks[i].occluded = True
                        self.tracks[i].missed = 0
                    occlusion_rows.append({
                        "frame_idx": frame_idx,
                        "timestamp": timestamp,
                        "track_ids": [self.tracks[i].track_id for i in nearby_i],
                        "cx": det["cx"],
                        "cy": det["cy"],
                    })

        # ------------------------------------------------------------------
        # Step 6 — increment miss counters.
        # Occluded tracks use a separate counter with 3× the tolerance so
        # legitimate collisions don't cause premature pruning.
        # ------------------------------------------------------------------
        for ut in unmatched_t:
            t = self.tracks[ut]
            if t.occluded:
                t.occluded_missed += 1
            else:
                t.missed += 1

        # ------------------------------------------------------------------
        # Step 7 — prune stale tracks.
        # Tentative tracks (hits < min_hits) die on first miss.
        # Occluded confirmed tracks use a 3× budget via occluded_missed.
        # ------------------------------------------------------------------
        def _keep(t: Track) -> bool:
            total_missed = t.missed + t.occluded_missed
            if total_missed == 0:
                return True
            if t.hits < self.min_hits:
                return False
            if t.occluded:
                return t.occluded_missed <= self.max_missed * 3
            return t.missed <= self.max_missed

        self.tracks = [t for t in self.tracks if _keep(t)]

        # ------------------------------------------------------------------
        # Step 7 — spawn new tracks for unmatched detections
        # ------------------------------------------------------------------
        self.tracks.extend(self._spawn(detections[ud]) for ud in unmatched_d)

        # ------------------------------------------------------------------
        # Step 8 — emit trajectory rows for confirmed tracks only
        # ------------------------------------------------------------------
        _empty_skel = np.empty((0, 2), dtype=np.intp)
        trajectory_rows: list[dict] = []
        for track in self.tracks:
            if track.hits < self.min_hits:
                continue
            det = track_id_to_det.get(track.track_id)
            # Speed from displacement of this frame's match (px/s).
            if det is not None:
                prev = prev_positions.get(track.track_id)
                if prev is not None:
                    dx = track.cx - prev[0]
                    dy = track.cy - prev[1]
                    speed = float(np.hypot(dx, dy)) / self.dt
                else:
                    speed = 0.0
            else:
                speed = 0.0
            trajectory_rows.append({
                "track_id":   track.track_id,
                "frame_idx":  frame_idx,
                "timestamp":  timestamp,
                "cx":         track.cx,
                "cy":         track.cy,
                "speed":      speed,
                "occluded":   track.occluded,
                "skeleton":   det["skeleton"] if det is not None else _empty_skel,
                "arc_length": det["arc_length"] if det is not None else 0.0,
                "tips":       det["tips"] if det is not None else (None, None),
            })

        return trajectory_rows, occlusion_rows
