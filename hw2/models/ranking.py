import numpy as np
import pandas as pd
from .data import L,M,N
from .graph import matrix,boost


def observations(d,ids,part):
    f = d[d.part==part]
    return matrix(f[f.y==1],ids).toarray()*2-matrix(f,ids).toarray()


def examples(pos,nbr,keep,obs,seen):
    # Один пример на каждую оценённую пару в списке опоры.
    mask = keep.reshape(nbr.shape)
    groups, edges, labels = [],[],[]
    for u,row in enumerate(pos):
        anchors = row.nonzero()[0]
        candidates = nbr[anchors]
        y = obs[u,candidates]
        i,j = np.where(mask[anchors] & (y!=0) & (seen[u,candidates]==0))
        groups.append(u*len(row)+anchors[i])
        edges.append(anchors[i]*L+j)
        labels.append(y[i,j]>0)
    return tuple(map(np.concatenate,(groups,edges,labels)))


def group_score(data,scores):
    groups,edges,y = data
    z = pd.DataFrame(dict(g=groups,y=y,s=scores[edges]))
    z = z.sort_values(['g','s'],ascending=[True,False],kind='stable')
    group = z.groupby('g')
    rank = group.cumcount()+1
    z['gain'] = np.where(rank<=10,z.y/np.log2(rank+1),0)
    summary = z.groupby('g').agg(n=('y','size'),p=('y','sum'),dcg=('gain','sum'))
    ok = summary.query('0 < p < n')
    ideal = np.cumsum(1/np.log2(np.arange(2,12)))
    return [len(summary),len(ok),(ok.dcg/ideal[ok.p.clip(upper=10)-1]).mean()]


def recommend(pos,excluded,nbr,scores,mask,limit=M):
    # Сумма голосов опор, с дополнительным весом лучшего совпадения.
    values = np.where(mask,scores,0).reshape(nbr.shape)
    out = np.full((N,limit),-1,dtype=int)
    for u,row in enumerate(pos):
        a = row.nonzero()[0]
        c = nbr[a].ravel()
        w = values[a].ravel()
        total = np.bincount(c,weights=w,minlength=len(row))
        best = np.zeros(len(row))
        np.maximum.at(best,c,w)
        score = total + 2*best
        ix = np.flatnonzero((score>0)&(excluded[u]==0))
        top = ix[np.argsort(-score[ix],kind='stable')[:limit]]
        out[u,:len(top)] = top
    return out


def evaluate(targets,rec,k):
    weights = 1/np.log2(np.arange(2,k+2))
    vals = []
    for goals,row in zip(targets,rec):
        if len(goals):
            hits = np.isin(row[:k],goals)
            vals.append((hits@weights/weights[:len(goals)].sum(),hits.sum()/len(goals)))
    return np.mean(vals,axis=0)


def goals(frame,ids,exclude):
    targets = [[] for _ in range(N)]
    reasons = dict(вне_каталога=0,известны=0,допущены=0)
    for u,i in zip(frame.u,ids.get_indexer(frame.id)):
        if i<0:
            reasons['вне_каталога']+=1
        elif exclude[u,i]:
            reasons['известны']+=1
        else:
            targets[u].append(i)
            reasons['допущены']+=1
    reasons['без_целей'] = sum(not t for t in targets)
    reasons['участники'] = N-reasons['без_целей']
    return targets,reasons


def popular(pos,exclude):
    order = np.argsort(-pos.sum(0),kind='stable')
    return np.array([order[row[order]==0][:10] for row in exclude])


def complete(rec,base):
    result = rec[:,:10].copy()
    for row,fallback in zip(result,base):
        used = set(row[row>=0])
        row[row<0] = [i for i in fallback if i not in used][:10-len(used)]
    assert all(len(set(r))==10 and min(r)>=0 for r in result)
    return result
