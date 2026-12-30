"""Ego4D Goal-Step as an EPIC-style domain split: E1 = iiith (source, 80/20 by video), E2 = bristol, E3 = kaust (target test streams)."""
import os, sys, json, glob, random, collections
import pandas as pd
W = f"/storage_server/{os.environ['USER']}/atom"; D = f"{W}/data/ego4d"; A = f"{D}/v2/annotations"
SPL = f"{W}/data/epic/MM-SADA_Domain_Adaptation_Splits/Ego4D_goalstep"
SRC, TGT, MINC = 'iiith', ['bristol', 'kaust'], 20; DRY = '--dry' in sys.argv
meta = {v['video_uid']: v for v in json.load(open(f"{D}/ego4d.json"))['videos']}
vids = {os.path.basename(p)[:-4]: p for p in glob.glob(f"{D}/v2/video_540ss/*.mp4")}
rows = []
for sp in ['train', 'val']:
    for v in json.load(open(f"{A}/goalstep_{sp}.json"))['videos']:
        u = v['video_uid']
        if u.startswith('grp-') or u not in vids: continue
        site = meta.get(u, {}).get('video_source')
        if site not in [SRC] + TGT: continue
        for s in v['segments']:
            if s['end_time'] - s['start_time'] < 2: continue
            rows.append(dict(u=u, site=site, cat=s['step_category'], t0=float(s['start_time']), t1=float(s['end_time'])))
cnt = collections.Counter((r['site'], r['cat']) for r in rows)
cats = sorted({r['cat'] for r in rows if all(cnt[(st, r['cat'])] >= MINC for st in [SRC] + TGT) and 'miscellaneous' not in r['cat'].lower()})
cid = {c: i for i, c in enumerate(cats)}; rows = [r for r in rows if r['cat'] in cid]
print(f'{len(cats)} classes:'); [print(f'  {i:2d}  {c}  ' + ' '.join(f"{st}:{cnt[(st, c)]}" for st in [SRC] + TGT)) for c, i in cid.items()]
src_v = sorted({r['u'] for r in rows if r['site'] == SRC}); random.Random(0).shuffle(src_v); test_v = set(src_v[:max(1, len(src_v) // 5)])
def dom(r):
    if r['site'] == SRC: return ('E1', 'test' if r['u'] in test_v else 'train')
    return ('E2' if r['site'] == TGT[0] else 'E3', 'test')
fps = {}
if not DRY:
    import decord
    for u in sorted({r['u'] for r in rows}):
        vr = decord.VideoReader(vids[u], ctx=decord.cpu(0), num_threads=1); fps[u] = (vr.get_avg_fps() or 30.0, len(vr))
out = collections.defaultdict(list)
for r in rows:
    f, n = fps.get(r['u'], (meta[r['u']]['video_metadata'].get('fps') or 30.0, 10 ** 9))
    s, e = int(r['t0'] * f), min(int(r['t1'] * f), n - 1)
    if e > s: out[dom(r)].append(dict(video_id=r['u'], start_frame=s, stop_frame=e, verb_class=cid[r['cat']], narration=r['cat'], dur=r['t1'] - r['t0']))
for (d, sp), L in sorted(out.items()):
    df = pd.DataFrame(L); est = sum(min(x, 96) * 2 / 8 for x in df.dur)
    print(f'{d}_{sp}: {len(df)} steps from {df.video_id.nunique()} videos, median {df.dur.median():.0f}s, ~{est:.0f} clips, classes present {df.verb_class.nunique()}/{len(cats)}')
    if not DRY: os.makedirs(SPL, exist_ok=True); df.to_pickle(f"{SPL}/{d}_{sp}.pkl")
if not DRY: json.dump(cats, open(f"{SPL}/classes.json", 'w'), indent=1); print('SPLITS WRITTEN', SPL)
