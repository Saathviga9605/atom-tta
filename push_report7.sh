W=/storage_server/2026_saathviga/atom; cd $W/code/atom
until [ -f $W/results/vlm/REPORT7.md ]; do sleep 120; done
mkdir -p results_snapshot; cp $W/results/vlm/REPORT7.md results_snapshot/; cat $W/results/vlm/vlm_tta7_s*.csv > results_snapshot/vlm_tta7_all.csv; cat $W/results/vlm/vlm_det7_s*.csv > results_snapshot/vlm_det7_all.csv
git add -A; git -c user.name=2026_saathviga -c user.email=2026_saathviga@wsai commit -qm "results: sweep 7 (false-alarm fixes) $(date)"
git pull -q --rebase origin main 2>/dev/null; git push origin main && echo PUSHED $(date)
