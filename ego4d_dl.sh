#!/bin/bash
W=/storage_server/$USER/atom; L=$W/envs/lab22/bin/lab22; D=$W/data/ego4d; export LAB22_API_KEY=$(cat ~/.lab22_key)
for s in val train; do
  echo "===== START $s $(date) ====="
  for try in 1 2 3; do $L download ego4d -o $D --parts video_540ss --uid-file $D/uids_$s.txt --no-metadata -y && break; echo "retry $try"; sleep 60; done
done
echo "EGO4D DOWNLOAD DONE $(date)"; du -sh $D
