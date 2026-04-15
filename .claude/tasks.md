# Tasks for l1-motility


## Rules
- Stop after each task and wait for approval before continuing
- Run tests after any code changes
- Update this file when a task is complete 

## Key tunable parameters: 
- --px-um (pixel calibration)
- --max-dist (assignment gate in pixels) 
- --max-missed (track dropout tolerance)
- --area-ratio (occlusion sensitivity). 

## Outputs: 
- processing/trajectories.csv (centroid + speed per track per frame) 
- processing/skeletons.csv (ordered skeleton points per track per frame) 
- processing/metrics.csv (per-track summary computed on clean frames only)
- processing/occlusions.csv (collision events with timestamp and involved
  IDs). 

## Tasks

- [x] 1. Add a skeletonizer for masks `./tracking/skeletonizer/__init__.py`.
        - Function the accepts mask and labels array
        - Endpoint pixels (neighbours == 1) are identified as the two body
          tips 
        - Skeleton is ordered tip-to-tip via least-cost path. 
        - Function yields an ordered coordinate array, arc length in pixels,
          and tip positions.
          
- [x] 2. Test skeletonizer `./tracking/skeletonizer/test.py`.
        - In directory tests/ create a script that generates 8-12 randomly
          distributed and oriented rectangles (are similarly shaped objects)
          on a 2000x2000 array and then applies the skeletonizer. Rectangles
          should fit in 80x80 roi.
        - Output should be two imshows side by side. Left: original random
          image. Right: skeletonized data
        - Repeat 5 times. 

- [x] 3. Impliment detection parsing `./tracking/tracker.py`
        - Create a class that for each, every non-zero label is converted to
          a detection dict containing label, centroid (cx, cy), area, skeleton
          coordinates, arc length, and tip positions. 

- [x] 4. State estimation with Kalman Filter `./tracking/tracker.py`
        - Each active track carries a 4-state constant-velocity Kalman filter
          [x, y, vx, vy]. At each frame, all tracks predict their next
          position before detections are evaluated.
- [x] 5. Assignment with Hungarian algorithm `./tracking/tracker.py` 
        - A cost matrix of Euclidean distances is built between predicted
          track positions and current-frame detections.
        - scipy.optimize.linear_sum_assignment solves the optimal one-to-one
          assignment. 
        - Assignments exceeding max-dist pixels are gated out. 
        - Unmatched detections spawn new tracks; unmatched tracks increment
          a missed-frame counter and are pruned after max-missed frames.
- [x] 6. Occlusion detection `. tracking/tracker.py` 
        - After assignment, each matched detection is tested against nearby
          unmatched tracks. 
        - If the detection area exceeds --area-ratio × the track's rolling
          mean area, a collision is inferred. 
        - Involved track IDs, frame index, timestamp, and merged blob centroid
          are written to occlusions.csv. 
        - Affected frames are flagged occluded=True in trajectory output.
          Kalman continues predicting through occlusion so identity is
          maintained at re-emergence. 

