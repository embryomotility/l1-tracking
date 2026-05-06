"""
Worm-chain trajectory construction from tracklet links and swaps.
"""

from typing import Optional


def build_merged_trajectory(
    root_tid: int,
    by_track: dict,
    links: list[tuple[int, int]],
    swaps: list[tuple[int, int, int]],
) -> list[tuple[int, int, float, float]]:
    """Collect detections for the worm chain containing *root_tid*.

    Follows both link edges (tracklet merges) and swap edges (identity
    corrections).  Swap tuple order encodes direction: ``track_a`` always
    owns frames *before* the swap frame, ``track_b`` owns frames *from* the
    swap frame.

    Tracks carry a direction label:
      'root'   — link-chain track; can add new chain members via swaps
      'before' — added as the pre-swap partner (upper bound set by swap);
                 further swaps only raise its lower bound, never add members
      'after'  — added as the post-swap partner (lower bound set by swap);
                 further swaps only lower its upper bound, never add members

    This prevents a track shared across two worm swaps from dragging unrelated
    tracks into the trajectory.

    Parameters
    ----------
    root_tid : int
        Any track in the worm chain to preview.
    by_track : dict
        Per-track trajectory lookup (track_id → sorted list of (frame_idx, cx, cy)).
    links : list of (from_id, to_id)
        Confirmed tracklet links.
    swaps : list of (frame_idx, track_a, track_b)
        Confirmed track-swap events.

    Returns
    -------
    list of (frame_idx, track_id, cx, cy)
        All detections in the worm chain, sorted by frame.
    """
    fwd: dict[int, int] = {a: b for a, b in links}
    bwd: dict[int, int] = {b: a for a, b in links}

    # Walk backward through links to the head of the chain.
    head = root_tid
    seen_h: set[int] = {head}
    while head in bwd and bwd[head] not in seen_h:
        head = bwd[head]
        seen_h.add(head)

    # Walk the full chain forward from head.
    chain: list[int] = []
    cur: Optional[int] = head
    seen_c: set[int] = set()
    while cur is not None and cur not in seen_c:
        chain.append(cur)
        seen_c.add(cur)
        cur = fwd.get(cur)

    def _fmin(t: int) -> int:
        pts = by_track.get(t, [])
        return pts[0][0] if pts else 0

    def _fmax(t: int) -> int:
        pts = by_track.get(t, [])
        return pts[-1][0] if pts else 10 ** 9

    segments: dict[int, tuple[int, int]] = {
        tid: (_fmin(tid), _fmax(tid)) for tid in chain
    }
    direction: dict[int, str] = {tid: 'root' for tid in chain}

    sorted_swaps = sorted(swaps, key=lambda s: s[0])
    queue: list[int] = list(chain)

    while queue:
        tid = queue.pop()

        for f, ta, tb in sorted_swaps:
            if ta != tid and tb != tid:
                continue

            flo, fhi = segments[tid]
            if not (flo <= f <= fhi):
                continue

            partner = tb if ta == tid else ta
            d = direction[tid]

            if d == 'root':
                if partner in segments:
                    continue
                if ta == tid:
                    segments[tid]      = (flo, f - 1)
                    segments[partner]  = (f, _fmax(partner))
                    direction[partner] = 'after'
                else:
                    segments[tid]      = (f, fhi)
                    segments[partner]  = (_fmin(partner), f - 1)
                    direction[partner] = 'before'
                queue.append(partner)

            elif d == 'before':
                # Only raise lower bound when this track is the 'after' partner (tb).
                # Encountering this track as 'ta' means the defining relationship; skip.
                if tb == tid:
                    segments[tid] = (max(flo, f), fhi)

            else:  # d == 'after'
                # Only lower upper bound when this track is the 'before' partner (ta).
                # Encountering this track as 'tb' means the defining relationship; skip.
                if ta == tid:
                    segments[tid] = (flo, min(fhi, f - 1))

    rows: list[tuple[int, int, float, float]] = []
    for tid, (flo, fhi) in segments.items():
        for fi, cx, cy in by_track.get(tid, []):
            if flo <= fi <= fhi:
                rows.append((fi, tid, cx, cy))

    rows.sort(key=lambda r: r[0])
    return rows
