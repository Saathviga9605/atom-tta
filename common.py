import os, glob, pickle
import pandas as pd
W = f"/storage_server/{os.environ['USER']}/atom"
EPIC = f"{W}/data/epic"; VID = f"{EPIC}/raw/EPIC-KITCHENS"
SPLITS = f"{EPIC}/MM-SADA_Domain_Adaptation_Splits"; CACHE = f"{W}/data/epic_cache"
OUT = f"{W}/results/epic"
DOM = {'D1': 'P08', 'D2': 'P01', 'D3': 'P22'}

def _read(p):
    try: return pd.read_pickle(p)
    except Exception:
        with open(p, 'rb') as f: return pickle.load(f, encoding='latin1')

def load_split(dom, split):
    c = sorted(glob.glob(f"{SPLITS}/**/{dom}_{split}*.pkl", recursive=True))
    if not c: raise FileNotFoundError(f"no split file for {dom}_{split} under {SPLITS}")
    df = _read(c[0])
    if not isinstance(df, pd.DataFrame): df = pd.DataFrame(df)
    cols = {k.lower(): k for k in df.columns}
    for n in ['video_id', 'start_frame', 'stop_frame', 'verb_class']:
        assert n in cols, f"column {n} missing in {c[0]}; columns: {list(df.columns)}"
    rows = [dict(video_id=str(r[cols['video_id']]), start=int(r[cols['start_frame']]),
                 stop=int(r[cols['stop_frame']]), label=int(r[cols['verb_class']])) for _, r in df.iterrows()]
    rows.sort(key=lambda r: (r['video_id'], r['start']))
    for i, r in enumerate(rows): r['idx'] = i
    return rows

def seg_path(dom, split, i): return f"{CACHE}/{dom}_{split}/{i:05d}.pkl"

def append_csv(path, header, row):
    new = not os.path.exists(path)
    with open(path, 'a') as f:
        if new: f.write(','.join(header) + '\n')
        f.write(','.join(map(str, row)) + '\n')
