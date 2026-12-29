W=/storage_server/2026_saathviga/atom; cd $W/code/atom
until [ -f $W/results/vlm/REPORT5.md ]; do sleep 120; done
mkdir -p results_snapshot; cp $W/results/vlm/REPORT5.md results_snapshot/; cat $W/results/vlm/vlm_tta5_s*.csv > results_snapshot/vlm_tta5_all.csv; cat $W/results/vlm/vlm_det5_s*.csv > results_snapshot/vlm_det5_all.csv
git add -A; git -c user.name=2026_saathviga -c user.email=2026_saathviga@wsai commit -qm "results: sweep 5 (online verb-change detector) $(date)"
git pull -q --rebase origin main 2>/dev/null; git push origin main && echo PUSHED $(date)
