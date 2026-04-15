# Threaded I/O Pattern for Detection Pipeline

## Problem

`scripts/l1_detection.py` processes 3600 frames sequentially. `grid[i]` (NDTiffGrid)
performs real disk I/O on every call — Dask lazy-load + 4-tile stitch + optional
background subtraction — leaving the GPU idle during reads.

## Solution

A background loader thread pre-reads and pre-converts frames into a bounded
`queue.Queue(maxsize=16)`, overlapping disk I/O with inference.

## Pattern

```python
import threading
import queue

def _loader_worker(grid, indices, q):
    for i in indices:
        tensor = _to_tensor(grid[i])   # disk I/O happens here
        q.put((i, tensor))
    q.put(None)                        # sentinel

load_q = queue.Queue(maxsize=16)
loader = threading.Thread(target=_loader_worker, args=(grid, indices, load_q), daemon=True)
loader.start()

with tqdm(total=len(indices)) as pbar:
    while True:
        item = load_q.get()
        if item is None:
            break
        i, tensor = item
        # inference here
        pbar.update(1)

loader.join()
```

## Key Details

- **Image loading**: uses `grid[i]` (NDTiffGrid / Dask-backed), not cv2. GIL is
  released during numpy/Dask reads so the loader thread genuinely runs in parallel.
- **`_to_tensor`** (uint8→float32, CPU-only) also runs in the loader thread — it is
  lightweight and thread-safe.
- **Queue size `maxsize=16`**: buffers ~16 frames. Each stitched frame is ~16 MB
  (float32, ~2048×2048), so the buffer is ~256 MB. Tune if memory is constrained.
- **Ordering preserved**: loader iterates in-order; queue is FIFO; output files are
  named by frame index `i` so results are always correctly ordered.
- **`daemon=True`**: loader thread will not block process exit if the main thread
  raises before draining the queue.

## Applied In

- `detect()` — full frame range `list(range(n_frames))`
- `parallel_detect()` — chunk of frames `chunk` (job_id / num_jobs slice)

## Files Modified

- `scripts/l1_detection.py` — only file changed
