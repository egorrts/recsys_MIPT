import csv
import gzip
import json
from pathlib import Path
import numpy as np
import pandas as pd

SEED = 42
N = 5000
K = 4000
L = 100
M = 100


def read_data(folder):
    rng = np.random.default_rng(SEED)
    csv.field_size_limit(100_000_000)
    users, items, sample_items = set(), set(), set()
    sample = []
    counts = np.zeros((2, 2), dtype=np.int64)
    with gzip.open(Path(folder)/'user_ratings.gz', 'rt', encoding='utf8') as f:
        for row in csv.DictReader(f):
            uid = int(row['userId'])
            assert uid not in users
            users.add(uid)
            take = len(sample) < N and rng.random() < .10
            parts = []
            for j, key in enumerate(['trainRatings', 'testRatings']):
                d = json.loads(row[key].replace("'", '"'))
                items.update(d)
                counts[0,j] += len(d)
                if take:
                    sample_items.update(d)
                    counts[1,j] += len(d)
                    parts.append({int(i): v for i,v in d.items()})
            if take:
                sample.append((uid,*parts))
    assert len(sample) == N
    stats = pd.DataFrame({'Пользователи':[len(users),N],
                          'Объекты':[len(items),len(sample_items)],
                          'Train':counts[:,0], 'Test':counts[:,1],
                          'Всего':counts.sum(axis=1)}, index=['Архив','Выборка'])
    return sample, stats


def split(sample):
    rng = np.random.default_rng(SEED)
    rows = []
    for u, (_,train,_) in enumerate(sample):
        keys = rng.permutation(sorted(train))
        for j,i in enumerate(keys):
            part = 0 if j < len(keys)*.6 else 1 if j < len(keys)*.8 else 2
            rows.append((u,i,train[i],part))
    return pd.DataFrame(rows, columns=['u','id','y','part'])


def metadata(folder, ids):
    with gzip.open(Path(folder)/'item_meta.gz','rt',encoding='utf8') as f:
        return {int(r['itemId']):(r['title'] or '', (r['content'] or '')[:1200])
                for r in csv.DictReader(f) if int(r['itemId']) in ids}
