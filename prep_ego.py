"""Decode Ego4D step segments into the EPIC cache format: frames at --fps, short side 256, at most --max_frames per step (uniformly subsampled if longer)."""
import os, argparse, pickle, glob, cv2, numpy as np
from multiprocessing import Pool
from collections import defaultdict
from common import *
ap = argparse.ArgumentParser(); ap.add_argument('--jobs', nargs='+', default=['E1:train', 'E1:test', 'E2:test', 'E3:test'])
ap.add_argument('--fps', type=float, default=2.0); ap.add_argument('--short', type=int, default=256); ap.add_argument('--max_frames', type=int, default=192)
ap.add_argument('--workers', type=int, default=8); ap.add_argument('--limit', type=int, default=0); A = ap.parse_args()
VIDS = {os.path.basename(p)[:-4]: p for p in glob.glob(f"{W}/data/ego4d/v2/video_540ss/*.mp4")}
def work(job):
    dom, split, vid, segs = job
    todo = [s for s in segs if not os.path.exists(seg_path(dom, split, s['idx']))]
    if not todo: return vid, 0, 'skip'
    if vid not in VIDS: return vid, 0, 'MISSING'
    import decord
    try: vr = decord.VideoReader(VIDS[vid], ctx=decord.cpu(0), num_threads=1)
    except Exception as e: return vid, 0, f'ERR {e}'
    n = len(vr); step = max(1, int(round((vr.get_avg_fps() or 30.0) / A.fps))); done = 0
    for s in todo:
        idx = [min(i, n - 1) for i in range(s['start'], max(s['start'] + 1, s['stop']), step)]
        if len(idx) > A.max_frames: idx = [idx[int(j)] for j in np.linspace(0, len(idx) - 1, A.max_frames)]
        try: fr = vr.get_batch(idx).asnumpy()
        except Exception as e: print('decode fail', vid, s['idx'], e, flush=True); continue
        jp = []
        for f in fr:
            h, w = f.shape[:2]; sc = A.short / min(h, w)
            f = cv2.resize(f, (int(round(w * sc)), int(round(h * sc))), interpolation=cv2.INTER_AREA)
            jp.append(cv2.imencode('.jpg', f[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes())
        out = seg_path(dom, split, s['idx']); tmp = out + '.tmp'
        with open(tmp, 'wb') as fh: pickle.dump(dict(frames=jp, **s), fh)
        os.replace(tmp, out); done += 1
    return vid, done, 'ok'
if __name__ == '__main__':
    jobs = []
    for j in A.jobs:
        d, sp = j.split(':'); os.makedirs(f"{CACHE}/{d}_{sp}", exist_ok=True); g = defaultdict(list)
        for r in load_split(d, sp): g[r['video_id']].append(r)
        jobs += [(d, sp, v, s) for v, s in g.items()]
    if A.limit: jobs = jobs[:A.limit]
    print(len(jobs), 'video jobs', flush=True)
    with Pool(A.workers) as p:
        for vid, n, st in p.imap_unordered(work, jobs): print(vid, n, st, flush=True)
    for j in A.jobs:
        d, sp = j.split(':'); print('CACHED', d, sp, len([f for f in os.listdir(f"{CACHE}/{d}_{sp}") if f.endswith('.pkl')]), '/', len(load_split(d, sp)))
    print('PREP DONE')
