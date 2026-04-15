# Threaded I/O Pattern for Detection Pipeline

## Problem

`scripts/l1_detection.py` processes 3600 frames sequentially. `grid[i]` (NDTiffGrid)
performs real disk I/O on every call — Dask lazy-load + 4-tile stitch + optional
background subtraction — leaving the GPU idle during reads.

The data lives on a **network drive** (mounted via `enp134s0f0`, 10GbE link). A single
loader thread was achieving ~33 MB/s and ~3 it/sec with the RTX 2080 Ti at only 17%
utilisation — purely I/O bound.

## Solution

A `ThreadPoolExecutor` in the loader thread issues concurrent tile reads, overlapping
network round-trips across frames. Frames arrive out-of-order into the queue (fine —
detection and saving are per-frame independent).

## Pattern

```python
import threading
import queue
from concurrent.futures import ThreadPoolExecutor, as_completed

def _loader_worker(grid, indices, q, num_threads=4):
    def _load(i):
        return i, _to_tensor(grid[i])   # disk I/O + tile stitch here

    with ThreadPoolExecutor(max_workers=num_threads) as executor:
        futures = {executor.submit(_load, i): i for i in indices}
        for future in as_completed(futures):
            q.put(future.result())
    q.put(None)  # sentinel

load_q = queue.Queue(maxsize=num_threads * 8)
loader = threading.Thread(
    target=_loader_worker,
    args=(grid, indices, load_q, num_threads),
    daemon=True,
)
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

- **Image loading**: uses `grid[i]` (NDTiffGrid / Dask-backed). Each frame involves
  4 network tile reads + stitch; parallelism hides per-read latency.
- **Out-of-order delivery**: `as_completed` enqueues frames as they finish. Output
  files are named by frame index `i` so results are always correctly ordered regardless
  of delivery order.
- **Queue size `maxsize=num_threads * 8`**: scales with thread count. Each stitched
  frame is ~16 MB (float32, ~2048×2048).
- **`_to_tensor`** (uint8→float32, CPU-only) runs inside each pool thread — lightweight
  and thread-safe.
- **`daemon=True`**: loader thread will not block process exit if main thread raises
  before draining the queue.

## Performance Results (RTX 2080 Ti, 10GbE network drive)

| Config | Network throughput | GPU utilisation | it/sec |
|---|---|---|---|
| 1 loader thread (original) | ~33 MB/s | 17% | ~3 |
| 4 loader threads | ~100 MB/s | ~40% | ~6–7 |
| 16 loader threads | ~100 MB/s | ~40% | ~6–7 |

Beyond 4 threads, additional loaders yield no gain — the GPU became the new bottleneck
at ~40% utilisation due to single-frame (batch=1) Mask R-CNN inference. The next
optimisation would be batched inference (batch size 4), but current throughput is
acceptable.

## CLI Flag

```bash
python l1_detection.py -m detect ... --load_threads 4   # default
```

## Applied In

- `detect()` — full frame range `list(range(n_frames))`
- `parallel_detect()` — chunk of frames `chunk` (job_id / num_jobs slice)

## Files Modified

- `scripts/l1_detection.py` — only file changed
