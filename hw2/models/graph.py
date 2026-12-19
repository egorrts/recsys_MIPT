import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.preprocessing import normalize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import HistGradientBoostingClassifier
from .data import K, N, L, SEED


def catalog(d):
    h = d[d.part==0]
    return h[h.y==1].groupby('id').size().sort_values(ascending=False,kind='stable').head(K).index


def matrix(frame, ids):
    col = ids.get_indexer(frame.id)
    ok = col >= 0
    return csr_matrix((np.ones(ok.sum(),dtype='f'),(frame.u.values[ok],col[ok])),shape=(N,len(ids)))


def boost(x,y):
    return HistGradientBoostingClassifier(max_iter=65,max_leaf_nodes=15,
        learning_rate=.09,l2_regularization=2,early_stopping=False,
        random_state=SEED).fit(x,y)


def build(d,ids,meta):
    h = d[d.part==0]
    b = matrix(h[h.y==1],ids)
    seen = matrix(h,ids)
    pos = b.toarray()
    pop = pos.sum(0)
    views = seen.toarray().sum(0)
    rate = (pop+20*h.y.mean())/(views+20)
    # P3: переход объект -> пользователь -> объект.
    walk = (normalize(b.T,norm='l1') @ normalize(b,norm='l1')).toarray()
    co = (b.T @ b).toarray()
    cosine = co / np.sqrt(pop[:,None]*pop)
    titles = [meta.get(i,('',''))[0] for i in ids]
    texts = [meta.get(i,('',''))[1] for i in ids]
    def tf(docs,**opts):
        return TfidfVectorizer(dtype=np.float32,min_df=2,max_df=.35,**opts).fit_transform(docs)
    words = tf(titles)
    title_sim = (words @ words.T).toarray()
    mix = .5*title_sim + .5*cosine
    np.fill_diagonal(mix,-1)
    nbr = np.argsort(-mix,axis=1,kind='stable')[:,:L].copy()
    a = np.repeat(np.arange(len(ids)),L)
    c = nbr.ravel()
    def sim(vec):
        return np.concatenate([np.asarray(vec[i].multiply(vec[j]).sum(1)).ravel()
            for i,j in zip(np.array_split(a,80),np.array_split(c,80))])
    # Разметка по основному тексту скрыта от классификатора.
    body = sim(tf(texts,max_features=60000))
    char = sim(tf(titles,analyzer='char_wb',ngram_range=(3,4)))
    x = pd.DataFrame(dict(title=title_sim[a,c],char=char,walk=walk[a,c],
        reverse=walk[c,a],cos=cosine[a,c],common=co[a,c],
        pop=pop[c],views=views[c],rate=rate[c],anchor_rate=rate[a]))
    valid = np.array([bool(t.strip()) for t in texts])
    known = valid[a]&valid[c]
    label = body >= .08
    # Обе ориентации одной пары всегда в одном фолде.
    hold = (np.minimum(a,c)*1009+np.maximum(a,c)*9176)%5==0
    rel = np.zeros(len(a))
    cols = ['title','char','walk','reverse','cos','common']
    for fold in [hold,~hold]:
        train = known & ~fold
        model = boost(x.loc[train,cols],label[train])
        rel[fold] = model.predict_proba(x.loc[fold,cols])[:,1]
    x['rel'] = rel
    keep = rel >= np.quantile(rel,.25)
    return x,nbr,keep,known,label,pos,seen.toarray(),titles
