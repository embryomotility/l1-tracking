# l1-tracking
Analysis pipeline for tracking of larval behavior post hatch.

## Modules

### `tracking/skeletonizer`

Skeletonizes larval instance masks. Entry points:

- **`skeletonize_instance(binary_mask)`** — skeletonizes a single 2-D binary
  mask. Returns an ordered coordinate array (tip-to-tip), arc length in
  pixels, and the two tip positions.
- **`skeletonize_mask(mask, labels)`** — applies `skeletonize_instance` to
  every non-zero label in a frame's label array. Returns a dict keyed by
  label value.

**Algorithm:** Zhang-Suen morphological thinning (vectorised numpy
implementation; no scikit-image dependency). Endpoint pixels — those with
exactly one 8-connected skeleton neighbor — are identified as the worm's body
tips. The skeleton is ordered tip-to-tip using Dijkstra's shortest path
(scipy sparse graph) so successive coordinates are spatially contiguous.

**Dependencies:** `numpy`, `scipy`.
