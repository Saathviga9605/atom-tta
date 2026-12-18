import os, argparse, pickle, cv2, numpy as np
from multiprocessing import Pool
from collections import defaultdict
from common import *
ap = argparse.ArgumentParser()
ap.add_argument('--doms', nargs='+', default=['D1', 'D2', 'D3']); ap.add_argument('--splits', nargs='+', default=['train', 'test'])
ap.add_argument('--stride', type=int, default=6); ap.add_argument('--short', type=int, default=256)
ap.add_argument('--max_frames', type=int, default=64); ap.add_argument('--workers', type=int, default=16)
A = ap.parse_args()

def work(job):
    dom, split, vid, segs = job
    todo = [s for s in segs if not os.path.exists(seg_path(dom, split, s['idx']))]
    if not todo: return vid, 0, 'skip'
    path = f"{VID}/{DOM[dom]}/videos/{vid}.MP4"
    if not os.path.exists(path): return vid, 0, 'MISSING'
    import decord
    try: vr = decord.VideoReader(path, ctx=decord.cpu(0), num_threads=1)
    except Exception as e: return vid, 0, f'ERR {e}'
    n = len(vr); done = 0
    for s in todo:
        idx = [min(i, n - 1) for i in range(s['start'], max(s['start'] + 1, s['stop']), A.stride)]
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
    for d in A.doms:
        for sp in A.splits:
            os.makedirs(f"{CACHE}/{d}_{sp}", exist_ok=True)
            g = defaultdict(list)
            for r in load_split(d, sp): g[r['video_id']].append(r)
            jobs += [(d, sp, v, s) for v, s in g.items()]
    print(len(jobs), 'video jobs', flush=True)
    with Pool(A.workers) as p:
        for vid, n, st in p.imap_unordered(work, jobs): print(vid, n, st, flush=True)
    for d in A.doms:
        for sp in A.splits:
            print('CACHED', d, sp, len(os.listdir(f"{CACHE}/{d}_{sp}")), '/', len(load_split(d, sp)))
    print('PREP DONE')
