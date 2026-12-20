"""NSL-KDD ikili saldırı tespiti deneyleri.
Kullanım: python nslkdd_deney.py <veri_klasoru> <cikti_klasoru>
"""
import sys, json, time, itertools, platform
import numpy as np, pandas as pd
import sklearn, xgboost
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler, FunctionTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from xgboost import XGBClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, confusion_matrix, roc_curve)

DATA, OUT = sys.argv[1], sys.argv[2]
SEEDS = [42, 7, 123, 2024, 31415]
GRID_SEED = 42

names = [l.split(',')[0].strip() for l in open(f'{DATA}/Field Names.csv').read().strip().splitlines()]
cols = names + ['label', 'difficulty']
atk = {}
for l in open(f'{DATA}/Attack Types.csv').read().strip().splitlines():
    a, b = l.split(','); atk[a.strip()] = b.strip()

def load(f):
    df = pd.read_csv(f'{DATA}/{f}', header=None, names=cols)
    y = (df.label != 'normal').astype(int).values
    cat = df.label.map(lambda s: 'normal' if s == 'normal' else atk.get(s, 'yeni'))
    X = df.drop(columns=['label', 'difficulty', 'num_outbound_cmds'])  # difficulty: sızıntı; num_outbound_cmds: sabit
    return X, y, cat.values

Xtr_all, ytr_all, cat_tr = load('KDDTrain+.txt')
Xte, yte, cat_te = load('KDDTest+.txt')
X21, y21, cat_21 = load('KDDTest-21.txt')
CAT = ['protocol_type', 'service', 'flag']
LOG = ['duration', 'src_bytes', 'dst_bytes']
NUM = [c for c in Xtr_all.columns if c not in CAT + LOG]

def prep():
    return ColumnTransformer([
        ('cat', OneHotEncoder(handle_unknown='ignore'), CAT),
        ('log', Pipeline([('l', FunctionTransformer(np.log1p, feature_names_out='one-to-one')), ('s', StandardScaler())]), LOG),
        ('num', StandardScaler(), NUM)])

def make(name, p, seed):
    if name == 'LR':  return LogisticRegression(max_iter=2000, C=p['C'], random_state=seed)
    if name == 'DT':  return DecisionTreeClassifier(max_depth=p['max_depth'], min_samples_leaf=p['min_samples_leaf'], random_state=seed)
    if name == 'RF':  return RandomForestClassifier(n_estimators=p['n_estimators'], max_depth=p['max_depth'], n_jobs=-1, random_state=seed)
    if name == 'XGB': return XGBClassifier(n_estimators=p['n_estimators'], max_depth=p['max_depth'], learning_rate=p['learning_rate'],
                                           tree_method='hist', n_jobs=-1, random_state=seed, eval_metric='logloss')
    if name == 'MLP': return MLPClassifier(hidden_layer_sizes=p['hidden'], alpha=p['alpha'], learning_rate_init=1e-3, batch_size=256,
                                           max_iter=200, early_stopping=True, validation_fraction=0.1, n_iter_no_change=10, random_state=seed)

GRIDS = {
 'LR':  {'C': [0.01, 0.1, 1, 10]},
 'DT':  {'max_depth': [10, 20, None], 'min_samples_leaf': [1, 5]},
 'RF':  {'n_estimators': [100, 300], 'max_depth': [20, None]},
 'XGB': {'n_estimators': [200, 400], 'max_depth': [4, 8], 'learning_rate': [0.1, 0.3]},
 'MLP': {'hidden': [(64,), (128, 64)], 'alpha': [1e-4, 1e-3]},
}

def split(seed):
    return train_test_split(Xtr_all, ytr_all, cat_tr, test_size=0.2, stratify=ytr_all, random_state=seed)

def metrics(y, p, s):
    return dict(accuracy=accuracy_score(y, p), precision=precision_score(y, p), recall=recall_score(y, p),
                f1=f1_score(y, p), roc_auc=roc_auc_score(y, s))

# 1) Izgara araması (doğrulama F1'i ile), tohum 42 bölünmesi
Xa, Xv, ya, yv, ca, cv = split(GRID_SEED)
pre = prep().fit(Xa); Xa_t, Xv_t = pre.transform(Xa), pre.transform(Xv)
grid_log, best = [], {}
for m, g in GRIDS.items():
    keys = list(g); bf = -1
    for vals in itertools.product(*[g[k] for k in keys]):
        p = dict(zip(keys, vals)); clf = make(m, p, GRID_SEED).fit(Xa_t, ya)
        f = f1_score(yv, clf.predict(Xv_t)); grid_log.append(dict(model=m, params=str(p), val_f1=f))
        print('grid', m, p, round(f, 5), flush=True)
        if f > bf: bf, best[m] = f, p
pd.DataFrame(grid_log).to_csv(f'{OUT}/izgara_aramasi.csv', index=False)
json.dump({k: {kk: (list(vv) if isinstance(vv, tuple) else vv) for kk, vv in v.items()} for k, v in best.items()},
          open(f'{OUT}/en_iyi_hiperparametreler.json', 'w'), indent=2)

def base(fn):
    g, n = fn.split('__', 1)
    return next(c for c in CAT if n.startswith(c + '_')) if g == 'cat' else n

# 2) 5 tohumla eğitim ve test
rows, catrows, cms, rocs, imps = [], [], {}, {}, {}
feat_names = None
for seed in SEEDS:
    Xa, Xv, ya, yv, ca, cv = split(seed)
    pre = prep().fit(Xa)
    Xa_t, Xv_t, Xte_t, X21_t = (pre.transform(z) for z in (Xa, Xv, Xte, X21))
    feat_names = pre.get_feature_names_out()
    for m in GRIDS:
        t0 = time.time(); clf = make(m, best[m], seed).fit(Xa_t, ya); tt = time.time() - t0
        for setname, X, y, c in [('egitim', Xa_t, ya, ca), ('dogrulama', Xv_t, yv, cv), ('KDDTest+', Xte_t, yte, cat_te), ('KDDTest-21', X21_t, y21, cat_21)]:
            p = clf.predict(X); s = clf.predict_proba(X)[:, 1]
            rows.append(dict(model=m, seed=seed, kume=setname, egitim_suresi_s=tt, **metrics(y, p, s)))
            if setname in ('KDDTest+', 'KDDTest-21'):
                for k in ['normal', 'dos', 'probe', 'r2l', 'u2r', 'yeni']:
                    mask = c == k
                    catrows.append(dict(model=m, seed=seed, kume=setname, kategori=k, n=int(mask.sum()),
                                        dogru_oran=float((p[mask] == y[mask]).mean())))
                if seed == GRID_SEED:
                    cms[f'{m}|{setname}'] = confusion_matrix(y, p, labels=[0, 1]).tolist()
                    fpr, tpr, _ = roc_curve(y, s); idx = np.linspace(0, len(fpr) - 1, min(len(fpr), 400)).astype(int)
                    rocs[f'{m}|{setname}'] = dict(fpr=fpr[idx].tolist(), tpr=tpr[idx].tolist())
        if seed == GRID_SEED and m == 'MLP':
            json.dump(dict(loss=clf.loss_curve_, val_score=clf.validation_scores_), open(f'{OUT}/mlp_egri.json', 'w'))
        if m in ('RF', 'XGB'):  # one-hot sütunları ana özelliğe toplanır (tohum başına)
            imps.setdefault(m, []).append(pd.Series(clf.feature_importances_, index=[base(f) for f in feat_names]).groupby(level=0).sum())
        print('done', seed, m, round(tt, 1), flush=True)

res = pd.DataFrame(rows); res.to_csv(f'{OUT}/tum_sonuclar.csv', index=False)
pd.DataFrame(catrows).to_csv(f'{OUT}/kategori_sonuclari.csv', index=False)
json.dump(cms, open(f'{OUT}/confusion_matrix_tohum42.json', 'w'), indent=1)
json.dump(rocs, open(f'{OUT}/roc_tohum42.json', 'w'))
for m, arr in imps.items():
    s = pd.concat(arr, axis=1).mean(axis=1).sort_values(ascending=False)
    s.to_csv(f'{OUT}/ozellik_onemi_{m}.csv', header=['onem'])
summary = res.groupby(['kume', 'model'])[['accuracy', 'precision', 'recall', 'f1', 'roc_auc', 'egitim_suresi_s']].agg(['mean', 'std'])
summary.to_csv(f'{OUT}/ozet_ortalama_std.csv')
# veri bölünme sayıları (tohum 42)
Xa, Xv, ya, yv, ca, cv = split(GRID_SEED)
cnt = {k: pd.Series(v).value_counts().to_dict() for k, v in [('egitim', ca), ('dogrulama', cv), ('KDDTest+', cat_te), ('KDDTest-21', cat_21)]}
json.dump(cnt, open(f'{OUT}/veri_bolunme_sayilari.json', 'w'), indent=2)
json.dump(dict(python=platform.python_version(), sklearn=sklearn.__version__, xgboost=xgboost.__version__, pandas=pd.__version__,
               numpy=np.__version__, ozellik_sayisi_kodlama_sonrasi=len(feat_names), seeds=SEEDS),
          open(f'{OUT}/ortam.json', 'w'), indent=2)
print(summary.round(4).to_string())
