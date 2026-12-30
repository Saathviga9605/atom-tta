# Ego4D pipeline status (2026-12-30 15:05 UTC)

```
10824 ego_tta PENDING 0:00 (DependencyNeverSatisfied)
```

## prep
```
8 classes:
E1_test: 60 steps from 16 videos, median 24s, ~587 clips, classes present 7/8
E1_train: 279 steps from 65 videos, median 21s, ~2403 clips, classes present 8/8
E2_test: 428 steps from 70 videos, median 18s, ~3137 clips, classes present 8/8
E3_test: 323 steps from 62 videos, median 16s, ~2322 clips, classes present 8/8
CACHED E1 train 3 / 279
CACHED E1 test 0 / 60
CACHED E2 test 0 / 428
CACHED E3 test 0 / 323
PREP DONE
CACHED E1 train 279 / 279
CACHED E1 test 60 / 60
CACHED E2 test 428 / 428
CACHED E3 test 323 / 323
PREP DONE
```

## train
```
train segments 279 classes 8
Traceback (most recent call last):
OSError: [Errno 101] Network is unreachable
Traceback (most recent call last):
    raise URLError(err)
urllib.error.URLError: <urlopen error [Errno 101] Network is unreachable>
```

TTA runs finished: 0 / 26

