# l1-tracking documentation

## Run order

The scripts for each dataset, in the order they should be run, are listed in
[pipeline_setup.md](pipeline_setup.md#workflow-for-each-dataset) (steps 1-11).
A condensed version is in the header of `bash/l1_pipeline.sh`.

## Contents

| Document | Description |
|----------|-------------|
| [pipeline_setup.md](pipeline_setup.md) | **Start here.** Pipeline design, continuous-training strategy, and the per-dataset workflow with scripts in run order. |
| [detection_training.md](detection_training.md) | Detector training setup and workflow. |
| [improve_detection.md](improve_detection.md) | Detection improvement decisions (bounding-box training data, flag/add detection tools). |
| [improve_hatch_classification.md](improve_hatch_classification.md) | Notes on improving the hatch classifier. |
| [tracker_training.md](tracker_training.md) | Collecting training data from manual worm-track assignments. |
| [tracking_improvement.md](tracking_improvement.md) | Tracking improvement log. |
| [threaded_io.md](threaded_io.md) | Threaded I/O pattern for the detection pipeline. |
| [tasks.md](tasks.md) | Task list for l1-motility. |
