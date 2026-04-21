#!/bin/bash
                               
###################################################################
#Script Name    :                                                                                           
#Description    :              
#Args               :                                                                                           
#Author         :Christopher Brittin
#Date           :2019-12-05                                                
#Email          :"cabritin" <at> "gmail." "com"                                          
  
#Example

###################################################################

train_embryo=(
    python -u scripts/objectdetector_maskrcnn.py
        train
        training/embryo_maskrcnn.ini
        -e 3 
        --batch_size 4
        --augment
        --mixed_precision
        --checkpoint_interval 5
        --early_stop_patience 3

    )

train_larva=(
    python -u scripts/objectdetector_maskrcnn.py
    train
    training/larva_maskrcnn.ini
    -e 3
    --batch_size 4
    --augment
    --mixed_precision
    --checkpoint_interval 5
    --early_stop_patience 3
)

#log_embryo=/home/cabrittin/bigd1/embryomotility/training/embryo_maskrcnn/logs/train.log
log_embryo=/home/brittinc/bigd1/emotility/training/l1/embryo_maskrcnn/logs/train.log
#log_larva=/home/cabrittin/bigd1/embryomotility/training/larva_maskrcnn/logs/train.log

# Don't exit on failure — we want both scripts to run
set +e

echo "=== Starting training pipeline ==="

echo "[INFO] Starting embryo detection training at $(date)"
"${train_embryo[@]}" > $log_embryo 2>&1
status1=$?
echo "[INFO] Finished embryo detection trainining at $(date) with exit code $status1"

echo "----------------------------------"

echo "[INFO] Starting larva detection training at $(date)"
#"${train_larva[@]}" > $log_larva 2>&1
#status2=$?
echo "[INFO] Finished larva detection training at $(date) with exit code $status2"

echo "=== Pipeline complete ==="
echo "[SUMMARY] train1 exit code: $status1"
#echo "[SUMMARY] train2 exit code: $status2"

# Optional: return non-zero if either failed
if [[ $status1 -ne 0 || $status2 -ne 0 ]]; then
    exit 1
else
    exit 0
fi

