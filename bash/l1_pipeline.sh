#!/bin/bash

###################################################################
# Script Name  : l1_pipeline.sh
# Description  : Dispatch script for the L1 tracking workflow.
#                Loads pipeline parameters from the EMOTILITY config
#                file and runs the specified subcommand.
#
#                The pipeline tag identifies the config section to use.
#                If not supplied via -t, the tag is read from
#                $data_dir/.pipetags (TOML: tag = "<value>").
#
# Subcommands  :
#   --- Automated steps (in workflow order) ---
#   detect_embryo   Detect embryos in frame 0 and write validation image
#   hatch           Run hatch classifier (infer + validate)
#   detect_larva    Detect larval worms across all frames
#   track           Run multi-target Kalman tracker
#   validate_track  Write tracker validation plots
#   apply_links     Apply manual tracklet link/swap corrections
#   aggregate       Aggregate embryo detections and larval tracks
#   validate_worms  Write worm-track validation plots
#
#   --- Interactive viewers (no config params required) ---
#   view_embryo     Annotate embryo ROIs in frame 0
#   view_hatch      Mark hatch frames per embryo (press 'h')
#   view_flag       Flag frames with missing larval detections
#   view_add        Add missing larval detections
#   view_link       Link broken tracklets and correct identity swaps
#   view_tracks     View larval trajectories
#   view_worms      View aggregated worm tracks
#
# Args          : -s <subcommand>  Subcommand to run (required)
#                 -d <data_dir>    Path to the dataset directory (required)
#                 -t <tag>         Pipeline/config tag (optional)
#
# Environment  : EMOTILITY_CFG   Path to the EMOTILITY config file (required
#                                 for automated subcommands)
#
# Author        : Christopher Brittin
# Date          : 2026-04-22
#
# Example       : l1_pipeline.sh -s detect_embryo -d /data/experiment_01
#               : l1_pipeline.sh -s track -d /data/experiment_01 -t l1_bf
#
#
# =====================================================================
# RECOMMENDED WORKFLOW
# =====================================================================
#
# Run all commands with:  l1_pipeline.sh -s <subcommand> -d $DATA_DIR
#
# STEP 1 — Detect embryos in frame 0
#   l1_pipeline.sh -s detect_embryo -d $DATA_DIR
#   Review:  validation/embryo_detection_frame0.png
#
# STEP 2 — Manually correct embryo detections (if needed)
#   l1_pipeline.sh -s view_embryo -d $DATA_DIR
#   (click to place/remove ROI boxes; press 's' to save)
#
# STEP 3 — Run hatch classifier
#   l1_pipeline.sh -s hatch -d $DATA_DIR
#   Review:  validation/hatch_classification.png
#
# STEP 4 — Manually correct hatch frame assignments (if needed)
#   l1_pipeline.sh -s view_hatch -d $DATA_DIR
#   (navigate to embryo; press 'h' to mark hatch frame; press 's' to save)
#
# STEP 5 — Detect larval worms across all frames
#   l1_pipeline.sh -s detect_larva -d $DATA_DIR
#
# STEP 6 — Flag frames with missing larval detections
#   l1_pipeline.sh -s view_flag -d $DATA_DIR
#   (press 'f' to flag current frame; press 's' to save)
#
# STEP 7 — Add missing larval detections to flagged frames
#   l1_pipeline.sh -s view_add -d $DATA_DIR
#   (draw bounding boxes; brush-edit masks; press 's' to save)
#
# STEP 8 — Run multi-target tracker
#   l1_pipeline.sh -s track -d $DATA_DIR
#   l1_pipeline.sh -s validate_track -d $DATA_DIR   # optional QC plots
#   Review:  processing/trajectories.csv
#            processing/trajectories_linked.csv (working copy for corrections)
#
# STEP 9 — Manually link broken tracklets and correct identity swaps
#   l1_pipeline.sh -s view_link -d $DATA_DIR
#   (link mode 'l': click track → click continuation;
#    swap mode 'x': navigate to swap frame, click both tracks;
#    press 'u' to undo last edit; press 's' to save)
#   Then apply corrections:
#   l1_pipeline.sh -s apply_links -d $DATA_DIR
#
# STEP 10 — Aggregate embryo detections and larval tracks
#   l1_pipeline.sh -s aggregate -d $DATA_DIR
#   l1_pipeline.sh -s validate_worms -d $DATA_DIR   # QC plots
#   l1_pipeline.sh -s view_worms -d $DATA_DIR       # interactive review
#   Review:  processing/worm_index.csv
#            processing/worm_tracks.csv
#
###################################################################

L1_ROOT="$(dirname "$(dirname "$(realpath "$0")")")"
cfg=$EMOTILITY_CFG
tag=""
data_dir=""
subcmd=""

AUTOMATED_CMDS="detect_embryo|hatch|detect_larva|track|validate_track|apply_links|aggregate|validate_worms"
VIEWER_CMDS="view_embryo|view_hatch|view_flag|view_add|view_link|view_tracks|view_worms"
ALL_CMDS="${AUTOMATED_CMDS}|${VIEWER_CMDS}"

usage() {
    echo "Usage: $0 -s <${ALL_CMDS}> -d <data_dir> [-t <tag>]"
    exit 1
}

while getopts ":s:t:d:" opt; do
    case $opt in
        s) subcmd="$OPTARG" ;;
        t) tag="$OPTARG" ;;
        d) data_dir="$OPTARG" ;;
        :) echo "Error: -$OPTARG requires an argument"; usage ;;
        \?) echo "Error: unknown option -$OPTARG"; usage ;;
    esac
done

if [[ -z "$subcmd" ]]; then
    echo "Error: -s <subcommand> is required"
    usage
fi

if [[ -z "$data_dir" ]]; then
    echo "Error: -d <data_dir> is required"
    usage
fi

# Validate subcommand
if ! [[ "$subcmd" =~ ^(detect_embryo|hatch|detect_larva|track|validate_track|apply_links|aggregate|validate_worms|view_embryo|view_hatch|view_flag|view_add|view_link|view_tracks|view_worms)$ ]]; then
    echo "Error: unknown subcommand '$subcmd'"
    usage
fi

# Viewer subcommands don't need a tag or config file
if [[ "$subcmd" =~ ^view_ ]]; then
    case "$subcmd" in
        view_embryo)
            python3 "$L1_ROOT/viewer/annotate_embryos.py" -d "$data_dir"
            ;;
        view_hatch)
            python3 "$L1_ROOT/viewer/annotate_embryos.py" -d "$data_dir"
            ;;
        view_flag)
            python3 "$L1_ROOT/viewer/flag_detections.py" -d "$data_dir"
            ;;
        view_add)
            python3 "$L1_ROOT/viewer/add_detections.py" -d "$data_dir"
            ;;
        view_link)
            python3 "$L1_ROOT/viewer/link_tracklets.py" -d "$data_dir"
            ;;
        view_tracks)
            python3 "$L1_ROOT/viewer/tracks.py" -d "$data_dir"
            ;;
        view_worms)
            python3 "$L1_ROOT/viewer/worm_index.py" -d "$data_dir"
            ;;
    esac
    exit $?
fi

# Automated subcommands require a tag and config file
if [[ -z "$tag" ]]; then
    pipetags="$data_dir/.pipetags"
    if [[ -f "$pipetags" ]]; then
        tag=$(grep -E '^\s*tag\s*=' "$pipetags" | head -1 | sed 's/.*=\s*"\(.*\)".*/\1/')
    fi
    if [[ -z "$tag" ]]; then
        echo "Error: tag not provided and could not be read from $data_dir/.pipetags"
        echo "Please provide a tag with -t <tag> or ensure $data_dir/.pipetags contains: tag = \"<value>\""
        exit 1
    fi
fi

cfg_get() {
    python3 -c "import configparser; c=configparser.ConfigParser(interpolation=configparser.ExtendedInterpolation()); c.read('$cfg'); print(c['$tag']['$1'])"
}

case "$subcmd" in
    detect_embryo)
        l1_embryo_model_path=$(cfg_get l1_embryo_model_path)
        l1_embryo_crop_h=$(cfg_get l1_embryo_crop_h)
        l1_embryo_crop_w=$(cfg_get l1_embryo_crop_w)
        l1_embryo_roi_x=$(cfg_get l1_embryo_roi_x)
        l1_embryo_roi_y=$(cfg_get l1_embryo_roi_y)

        python3 "$L1_ROOT/scripts/l1_detection.py" -m detect \
            --detector embryo \
            -d "$data_dir" \
            --model_path $l1_embryo_model_path \
            --roi_x $l1_embryo_roi_x \
            --roi_y $l1_embryo_roi_y \
            --crop_h $l1_embryo_crop_h \
            --crop_w $l1_embryo_crop_w

        python3 "$L1_ROOT/scripts/l1_detection.py" -m visualize_detections \
            --detector embryo \
            -d "$data_dir" \
            --roi_x $l1_embryo_roi_x \
            --roi_y $l1_embryo_roi_y
        ;;

    hatch)
        l1_hatch_clf_path=$(cfg_get l1_hatch_clf_path)

        python3 "$L1_ROOT/scripts/run_hatch_classifier.py" -m infer \
            -d "$data_dir" \
            --clf_path $l1_hatch_clf_path

        python3 "$L1_ROOT/scripts/run_hatch_classifier.py" -m validate \
            -d "$data_dir" \
            --clf_path $l1_hatch_clf_path
        ;;

    detect_larva)
        l1_model_path=$(cfg_get l1_model_path)
        l1_roi_x=$(cfg_get l1_roi_x)
        l1_roi_y=$(cfg_get l1_roi_y)
        l1_threshold=$(cfg_get l1_detection_threshold)

        python3 "$L1_ROOT/scripts/l1_detection.py" -m detect \
            --detector larva \
            -d "$data_dir" \
            --model_path $l1_model_path \
            --roi_x $l1_roi_x \
            --roi_y $l1_roi_y \
            --threshold $l1_threshold
        ;;

    track)
        l1_max_dist=$(cfg_get l1_max_dist)
        l1_max_missed=$(cfg_get l1_max_missed)
        l1_area_ratio=$(cfg_get l1_area_ratio)
        l1_dt=$(cfg_get l1_dt)
        l1_px_um=$(cfg_get l1_px_um)
        l1_larva_label=$(cfg_get l1_larva_label)

        python3 "$L1_ROOT/scripts/run_l1_tracking.py" -m track \
            -d "$data_dir" \
            --max_dist $l1_max_dist \
            --max_missed $l1_max_missed \
            --area_ratio $l1_area_ratio \
            --dt $l1_dt \
            --px_um $l1_px_um \
            --larva_label $l1_larva_label
        ;;

    validate_track)
        python3 "$L1_ROOT/scripts/run_l1_tracking.py" -m validate_tracks \
            -d "$data_dir"
        ;;

    apply_links)
        python3 "$L1_ROOT/scripts/apply_tracklet_links.py" -d "$data_dir"
        ;;

    aggregate)
        l1_match_radius=$(cfg_get l1_match_radius)
        l1_hatch_window=$(cfg_get l1_hatch_window)
        l1_fov_boundary=$(cfg_get l1_fov_boundary)

        python3 "$L1_ROOT/scripts/aggregate_embryo_tracks.py" \
            -d "$data_dir" \
            --match-radius $l1_match_radius \
            --hatch-window $l1_hatch_window \
            --fov-boundary $l1_fov_boundary
        ;;

    validate_worms)
        python3 "$L1_ROOT/scripts/validate_worm_tracks.py" -d "$data_dir"
        ;;

esac
