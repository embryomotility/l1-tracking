"""
Tracking pipeline for C. elegans L1 motility analysis.

Provides detection parsing, Kalman filtering, Hungarian assignment, and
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
# Kalman Filter
# ---------------------------------------------------------------------------

class KalmanTrack:
    """
    Single-target constant-velocity Kalman filter with state [x, y, vx, vy].

    The state vector represents centroid position and velocity in pixel
    coordinates. Position measurements (cx, cy) are used for updates.

    Parameters
    ----------
    cx : float
        Initial centroid x (column) in pixels.
    cy : float
        Initial centroid y (row) in pixels.
    dt : float
        Time step between frames (seconds). Default 1.0.
    process_noise : float
        Scalar multiplier for the process-noise covariance Q.
    measurement_noise : float
        Scalar multiplier for the measurement-noise covariance R.
    """

    # State-transition matrix F (constant velocity model)
    #   x'  = x  + vx*dt
    #   y'  = y  + vy*dt
    #   vx' = vx
    #   vy' = vy
    _F_base = np.array([
        [1., 0., 1., 0.],
        [0., 1., 0., 1.],
        [0., 0., 1., 0.],
        [0., 0., 0., 1.],
    ], dtype=np.float64)

    # Measurement matrix H — we observe (x, y) only
    _H = np.array([
        [1., 0., 0., 0.],
        [0., 1., 0., 0.],
    ], dtype=np.float64)

    def __init__(
        self,
        cx: float,
        cy: float,
        dt: float = 1.0,
        process_noise: float = 1.0,
        measurement_noise: float = 10.0,
    ) -> None:
        """
        Initialise the filter at the given centroid.

        Parameters
        ----------
        cx : float
            Initial x (column) position in pixels.
        cy : float
            Initial y (row) position in pixels.
        dt : float
            Frame-to-frame time step used in the transition matrix.
        process_noise : float
            Scale for the process-noise covariance Q.
        measurement_noise : float
            Scale for the measurement-noise covariance R.
        """
        self.dt = dt

        # Build F with the correct dt
        self.F = self._F_base.copy()
        self.F[0, 2] = dt
        self.F[1, 3] = dt

        self.H = self._H.copy()

        # State vector: [x, y, vx, vy]
        self.x = np.array([cx, cy, 0.0, 0.0], dtype=np.float64)

        # State covariance — large initial uncertainty on velocity
        self.P = np.diag([10.0, 10.0, 100.0, 100.0])

        # Process noise covariance Q (models acceleration as noise)
        q = process_noise
        self.Q = q * np.array([
            [dt**4 / 4, 0.,        dt**3 / 2, 0.       ],
            [0.,        dt**4 / 4, 0.,        dt**3 / 2],
            [dt**3 / 2, 0.,        dt**2,     0.       ],
            [0.,        dt**3 / 2, 0.,        dt**2    ],
        ], dtype=np.float64)

        # Measurement noise covariance R
        r = measurement_noise
        self.R = r * np.eye(2, dtype=np.float64)

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def predict(self) -> NDArray[np.float64]:
        """
        Propagate state one time step forward (no measurement).

        Updates ``self.x`` and ``self.P`` in place.

        Returns
        -------
        NDArray[np.float64]
            Predicted position [x, y], shape (2,).
        """
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        return self.x[:2].copy()

    def update(self, cx: float, cy: float) -> None:
        """
        Correct the filter with a position measurement.

        Applies the standard Kalman update equations and modifies
        ``self.x`` and ``self.P`` in place.

        Parameters
        ----------
        cx : float
            Measured x (column) centroid in pixels.
        cy : float
            Measured y (row) centroid in pixels.
        """
        z = np.array([cx, cy], dtype=np.float64)
        y = z - self.H @ self.x                         # innovation
        S = self.H @ self.P @ self.H.T + self.R         # innovation covariance
        K = self.P @ self.H.T @ np.linalg.inv(S)        # Kalman gain
        self.x = self.x + K @ y
        I = np.eye(4, dtype=np.float64)
        self.P = (I - K @ self.H) @ self.P

    @property
    def position(self) -> NDArray[np.float64]:
        """
        Current estimated position [x, y] without advancing the filter.

        Returns
        -------
        NDArray[np.float64]
            Shape (2,) array [x, y].
        """
        return self.x[:2].copy()

    @property
    def velocity(self) -> NDArray[np.float64]:
        """
        Current estimated velocity [vx, vy].

        Returns
        -------
        NDArray[np.float64]
            Shape (2,) array [vx, vy].
        """
        return self.x[2:].copy()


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

            detections.append({
                'label': int(lbl),
                'cx': cx,
                'cy': cy,
                'area': area,
                'skeleton': skel['coords'],
                'arc_length': skel['arc_length'],
                'tips': skel['tips'],
            })

        return detections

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
        from tracking.detection import decode_masks  # avoid circular import at module level

        rles = payload.get('masks', [])
        class_labels = payload.get('labels', [])
        boxes = payload.get('boxes', [])

        if not rles:
            return []

        # masks shape: (H, W, N) — uint8 binary per-instance masks
        masks_hwn: NDArray = decode_masks(rles)

        detections: list[Detection] = []
        for i, cls_label in enumerate(class_labels):
            if self.larva_label is not None and cls_label != self.larva_label:
                continue

            binary_mask: NDArray = masks_hwn[:, :, i]  # (H, W)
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
                'area': area,
                'skeleton': coords,
                'arc_length': arc_length,
                'tips': tips,
            })

        return detections


# ---------------------------------------------------------------------------
# Track — single-target state container
# ---------------------------------------------------------------------------

@dataclass
class Track:
    """
    State container for one tracked target.

    Wraps a :class:`KalmanTrack` and carries book-keeping fields used by
    :class:`Tracker`: miss counter, occlusion flag, and a rolling area history
    for collision detection.

    Parameters
    ----------
    track_id : int
        Unique identifier assigned by :class:`Tracker`.
    kf : KalmanTrack
        The Kalman filter managing this target's state.
    missed : int
        Number of consecutive frames without a matched detection.
    occluded : bool
        True when this track is currently inside a merged-blob occlusion.
    area_history : deque[int]
        Recent detection areas used to compute the rolling mean.
    """

    track_id: int
    kf: KalmanTrack
    missed: int = 0
    occluded: bool = False
    area_history: deque = field(default_factory=deque)

    @classmethod
    def from_detection(
        cls,
        track_id: int,
        detection: Detection,
        dt: float,
        process_noise: float,
        measurement_noise: float,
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
        dt : float
            Frame time step in seconds.
        process_noise : float
            Kalman process-noise scale.
        measurement_noise : float
            Kalman measurement-noise scale.
        area_history_len : int
            Maximum number of area samples to retain.

        Returns
        -------
        Track
        """
        kf = KalmanTrack(
            detection["cx"], detection["cy"],
            dt=dt,
            process_noise=process_noise,
            measurement_noise=measurement_noise,
        )
        ah: deque = deque([detection["area"]], maxlen=area_history_len)
        return cls(track_id=track_id, kf=kf, missed=0, occluded=False, area_history=ah)

    @property
    def mean_area(self) -> float:
        """Rolling mean detection area (0.0 if history is empty)."""
        return float(np.mean(self.area_history)) if self.area_history else 0.0

    def absorb_detection(self, detection: Detection) -> None:
        """
        Incorporate a matched detection into the track state.

        Updates the Kalman filter, resets the miss counter and occlusion flag,
        and appends the new area to the rolling history.

        Parameters
        ----------
        detection : Detection
            Matched detection dict for the current frame.
        """
        self.kf.update(detection["cx"], detection["cy"])
        self.missed = 0
        self.occluded = False
        self.area_history.append(detection["area"])


# ---------------------------------------------------------------------------
# Tracker — multi-target manager
# ---------------------------------------------------------------------------

class Tracker:
    """
    Multi-target tracker using Hungarian assignment and constant-velocity
    Kalman filters.

    At each frame :meth:`update` is called with a list of :class:`Detection`
    dicts. It returns per-frame trajectory rows and any new occlusion events
    so the caller can accumulate them into CSV outputs.

    Parameters
    ----------
    max_dist : float
        Maximum Euclidean distance (pixels) for a valid track–detection
        assignment.  Assignments beyond this gate are rejected.
    max_missed : int
        Tracks that miss more than this many consecutive frames are pruned.
    area_ratio : float
        If a matched detection area exceeds ``area_ratio × track mean area``,
        a collision is inferred for nearby unmatched tracks.
    dt : float
        Frame-to-frame time step in seconds (passed to :class:`KalmanTrack`).
    process_noise : float
        Kalman process-noise scale.
    measurement_noise : float
        Kalman measurement-noise scale.
    area_history_len : int
        Number of recent frames used to compute the rolling mean area.
    """

    def __init__(
        self,
        max_dist: float = 50.0,
        max_missed: int = 5,
        area_ratio: float = 1.5,
        dt: float = 1.0,
        process_noise: float = 1.0,
        measurement_noise: float = 10.0,
        area_history_len: int = 10,
    ) -> None:
        """
        Initialise the tracker with tunable hyper-parameters.

        Parameters
        ----------
        max_dist : float
            Assignment gate in pixels.
        max_missed : int
            Track dropout tolerance (frames).
        area_ratio : float
            Occlusion area-size sensitivity.
        dt : float
            Frame time step (seconds).
        process_noise : float
            Kalman process-noise scale.
        measurement_noise : float
            Kalman measurement-noise scale.
        area_history_len : int
            Rolling area window length (frames).
        """
        self.max_dist = max_dist
        self.max_missed = max_missed
        self.area_ratio = area_ratio
        self.dt = dt
        self.process_noise = process_noise
        self.measurement_noise = measurement_noise
        self.area_history_len = area_history_len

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
            The newly created (but not yet appended) track.
        """
        t = Track.from_detection(
            track_id=self._next_id,
            detection=detection,
            dt=self.dt,
            process_noise=self.process_noise,
            measurement_noise=self.measurement_noise,
            area_history_len=self.area_history_len,
        )
        self._next_id += 1
        return t

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def update(
        self,
        frame_idx: int,
        detections: list[Detection],
        timestamp: Optional[float] = None,
    ) -> tuple[list[dict], list[dict]]:
        """
        Process one frame of detections.

        Steps performed:

        1. **Predict** all active tracks one step forward.
        2. **Cost matrix** — Euclidean distances between predicted positions
           and detection centroids.
        3. **Hungarian assignment** via ``linear_sum_assignment``; assignments
           beyond ``max_dist`` are gated out.
        4. **Update** matched tracks (Kalman correction + area history).
        5. **Occlusion detection** — matched detections whose area exceeds
           ``area_ratio × track mean area`` are checked for nearby unmatched
           tracks; a collision record is emitted for each such event.
        6. **Miss counter** incremented for unmatched tracks.
        7. **Prune** tracks whose miss counter exceeds ``max_missed``.
        8. **Spawn** new tracks for unmatched detections.
        9. **Trajectory rows** emitted for all active tracks.

        Parameters
        ----------
        frame_idx : int
            Zero-based index of the current frame.
        detections : list[Detection]
            Detection dicts for the current frame (from
            :meth:`DetectionParser.parse_frame`).
        timestamp : float, optional
            Wall-clock time of the frame in seconds.  Defaults to
            ``frame_idx × dt``.

        Returns
        -------
        trajectory_rows : list[dict]
            One dict per active track with keys ``track_id``, ``frame_idx``,
            ``timestamp``, ``cx``, ``cy``, ``speed``, ``occluded``.
        occlusion_rows : list[dict]
            One dict per collision event with keys ``frame_idx``,
            ``timestamp``, ``track_ids``, ``cx``, ``cy``.
        """
        if timestamp is None:
            timestamp = float(frame_idx) * self.dt

        # ------------------------------------------------------------------
        # Step 1 — predict all tracks
        # ------------------------------------------------------------------
        predicted: list[NDArray[np.float64]] = [t.kf.predict() for t in self.tracks]

        n_t = len(self.tracks)
        n_d = len(detections)

        matched_t: set[int] = set()
        matched_d: set[int] = set()
        matches: list[tuple[int, int]] = []

        # ------------------------------------------------------------------
        # Steps 2–3 — cost matrix + Hungarian assignment + gating
        # ------------------------------------------------------------------
        if n_t > 0 and n_d > 0:
            cost = np.array(
                [
                    [
                        float(np.hypot(
                            predicted[i][0] - detections[j]["cx"],
                            predicted[i][1] - detections[j]["cy"],
                        ))
                        for j in range(n_d)
                    ]
                    for i in range(n_t)
                ],
                dtype=np.float64,
            )
            row_ind, col_ind = linear_sum_assignment(cost)
            for r, c in zip(row_ind, col_ind):
                if cost[r, c] <= self.max_dist:
                    matches.append((r, c))
                    matched_t.add(r)
                    matched_d.add(c)

        unmatched_t: list[int] = [i for i in range(n_t) if i not in matched_t]
        unmatched_d: list[int] = [j for j in range(n_d) if j not in matched_d]

        # ------------------------------------------------------------------
        # Step 4 — update matched tracks
        # Capture pre-update mean areas for occlusion detection (step 5).
        # Build track_id→detection map so skeleton data can be emitted in
        # trajectory rows (step 9) without changing the return signature.
        # ------------------------------------------------------------------
        pre_update_mean_area: dict[int, float] = {
            r: self.tracks[r].mean_area for r, _ in matches
        }
        track_id_to_det: dict[int, Detection] = {}
        for r, c in matches:
            track_id_to_det[self.tracks[r].track_id] = detections[c]
            self.tracks[r].absorb_detection(detections[c])

        # ------------------------------------------------------------------
        # Step 5 — occlusion detection
        # ------------------------------------------------------------------
        occlusion_rows: list[dict] = []
        for r, c in matches:
            track = self.tracks[r]
            det = detections[c]
            mean_area = pre_update_mean_area[r]
            if mean_area > 0.0 and det["area"] > self.area_ratio * mean_area:
                # Identify unmatched tracks whose predicted position falls
                # within max_dist of the merged-blob centroid.
                nearby: list[int] = [
                    ut
                    for ut in unmatched_t
                    if np.hypot(
                        self.tracks[ut].kf.position[0] - det["cx"],
                        self.tracks[ut].kf.position[1] - det["cy"],
                    )
                    <= self.max_dist
                ]
                if nearby:
                    involved_ids = [track.track_id] + [
                        self.tracks[ut].track_id for ut in nearby
                    ]
                    for ut in nearby:
                        self.tracks[ut].occluded = True
                    track.occluded = True
                    occlusion_rows.append(
                        {
                            "frame_idx": frame_idx,
                            "timestamp": timestamp,
                            "track_ids": involved_ids,
                            "cx": det["cx"],
                            "cy": det["cy"],
                        }
                    )

        # ------------------------------------------------------------------
        # Step 6 — increment miss counters
        # ------------------------------------------------------------------
        for ut in unmatched_t:
            self.tracks[ut].missed += 1

        # ------------------------------------------------------------------
        # Step 7 — prune stale tracks
        # ------------------------------------------------------------------
        self.tracks = [t for t in self.tracks if t.missed <= self.max_missed]

        # ------------------------------------------------------------------
        # Step 8 — spawn new tracks for unmatched detections
        # ------------------------------------------------------------------
        new_tracks: list[Track] = [self._spawn(detections[ud]) for ud in unmatched_d]
        self.tracks.extend(new_tracks)

        # ------------------------------------------------------------------
        # Step 9 — emit trajectory rows for all active tracks.
        # Matched tracks carry skeleton/arc_length/tips from their detection.
        # Kalman-only (unmatched) tracks carry empty skeleton fields.
        # ------------------------------------------------------------------
        _empty_skel = np.empty((0, 2), dtype=np.intp)
        trajectory_rows: list[dict] = []
        for track in self.tracks:
            vel = track.kf.velocity
            speed = float(np.hypot(vel[0], vel[1]))
            pos = track.kf.position
            det = track_id_to_det.get(track.track_id)
            trajectory_rows.append(
                {
                    "track_id": track.track_id,
                    "frame_idx": frame_idx,
                    "timestamp": timestamp,
                    "cx": float(pos[0]),
                    "cy": float(pos[1]),
                    "speed": speed,
                    "occluded": track.occluded,
                    "skeleton": det["skeleton"] if det is not None else _empty_skel,
                    "arc_length": det["arc_length"] if det is not None else 0.0,
                    "tips": det["tips"] if det is not None else (None, None),
                }
            )

        return trajectory_rows, occlusion_rows
