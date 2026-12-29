W=/storage_server/2026_saathviga/atom; cd $W/code/atom
until [ -f $W/results/vlm/REPORT6.md ]; do sleep 120; done
mkdir -p results_snapshot; cp $W/results/vlm/REPORT6.md results_snapshot/; cat $W/results/vlm/vlm_tta6_s*.csv > results_snapshot/vlm_tta6_all.csv; cat $W/results/vlm/vlm_diag6_s*.csv > results_snapshot/vlm_diag6_all.csv
git add -A; git -c user.name=2026_saathviga -c user.email=2026_saathviga@wsai commit -qm "results: sweep 6 (detector error decomposition) $(date)"
git pull -q --rebase origin main 2>/dev/null; git push origin main && echo PUSHED $(date)
