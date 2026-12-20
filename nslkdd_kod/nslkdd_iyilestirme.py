"""Eşik ayarı ve sınıf ağırlığı denemeleri (XGBoost, MLP).
Tüm seçimler yalnızca doğrulama kümesi (KDDTrain+'ın %20'si) ile yapılır; test kümeleri yalnızca raporlama içindir.
Kullanım: python nslkdd_iyilestirme.py <veri_klasoru> <sonuc_klasoru>  (sonuc_klasoru'nda en_iyi_hiperparametreler.json olmalı)
"""
import sys, json
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler, FunctionTransformer
from sklearn.pipeline import Pipeline
from sklearn.neural_network import MLPClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, precision_recall_curve

DATA, OUT = sys.argv[1], sys.argv[2]
SEEDS = [42, 7, 123, 2024, 31415]
WEIGHTS = [1, 2, 4, 8]          # saldırı sınıfına verilen ağırlık (normal = 1)
best = json.load(open(f'{OUT}/en_iyi_hiperparametreler.json'))

names = [l.split(',')[0].strip() for l in open(f'{DATA}/Field Names.csv').read().strip().splitlines()]
cols = names + ['label', 'difficulty']
def load(f):
    df = pd.read_csv(f'{DATA}/{f}', header=None, names=cols)
    return df.drop(columns=['label', 'difficulty', 'num_outbound_cmds']), (df.label != 'normal').astype(int).values
Xtr_all, ytr_all = load('KDDTrain+.txt'); Xte, yte = load('KDDTest+.txt'); X21, y21 = load('KDDTest-21.txt')
CAT = ['protocol_type', 'service', 'flag']; LOG = ['duration', 'src_bytes', 'dst_bytes']
NUM = [c for c in Xtr_all.columns if c not in CAT + LOG]
def prep():
    return ColumnTransformer([('cat', OneHotEncoder(handle_unknown='ignore'), CAT),
        ('log', Pipeline([('l', FunctionTransformer(np.log1p, feature_names_out='one-to-one')), ('s', StandardScaler())]), LOG),
        ('num', StandardScaler(), NUM)])
def make(m, seed):
    p = best[m]
    if m == 'XGB': return XGBClassifier(n_estimators=p['n_estimators'], max_depth=p['max_depth'], learning_rate=p['learning_rate'],
                                        tree_method='hist', n_jobs=-1, random_state=seed, eval_metric='logloss')
    return MLPClassifier(hidden_layer_sizes=tuple(p['hidden']), alpha=p['alpha'], learning_rate_init=1e-3, batch_size=256, max_iter=200,
                         early_stopping=True, validation_fraction=0.1, n_iter_no_change=10, random_state=seed)
def met(y, s, t):
    p = (s >= t).astype(int)
    return dict(accuracy=accuracy_score(y, p), precision=precision_score(y, p, zero_division=0), recall=recall_score(y, p),
                f1=f1_score(y, p), roc_auc=roc_auc_score(y, s))
def best_threshold(y, s):  # doğrulama F1'ini en yükselten eşik
    pr, rc, th = precision_recall_curve(y, s)
    f = 2 * pr[:-1] * rc[:-1] / np.clip(pr[:-1] + rc[:-1], 1e-12, None)
    return float(th[np.argmax(f)])

rows = []
for seed in SEEDS:
    Xa, Xv, ya, yv = train_test_split(Xtr_all, ytr_all, test_size=0.2, stratify=ytr_all, random_state=seed)
    pre = prep().fit(Xa); Xa_t, Xv_t, Xte_t, X21_t = (pre.transform(z) for z in (Xa, Xv, Xte, X21))
    for m in ['XGB', 'MLP']:
        for w in WEIGHTS:
            sw = np.where(ya == 1, w, 1.0)
            clf = make(m, seed).fit(Xa_t, ya, sample_weight=sw)
            sv, st, s21 = (clf.predict_proba(z)[:, 1] for z in (Xv_t, Xte_t, X21_t))
            tb = best_threshold(yv, sv)
            for tname, t in [('0.5', 0.5), ('dogrulama_F1_max', tb)]:
                for k, y, s in [('dogrulama', yv, sv), ('KDDTest+', yte, st), ('KDDTest-21', y21, s21)]:
                    rows.append(dict(model=m, seed=seed, agirlik=w, esik_kurali=tname, esik=t, kume=k, **met(y, s, t)))
            print(seed, m, w, round(tb, 4), flush=True)
r = pd.DataFrame(rows); r.to_csv(f'{OUT}/iyilestirme_tum.csv', index=False)

# Seçim kuralı (yalnızca doğrulama): her model için doğrulama F1 ortalaması en yüksek ağırlık; eşit olursa daha küçük ağırlık
v = r[(r.kume == 'dogrulama') & (r.esik_kurali == '0.5')].groupby(['model', 'agirlik']).f1.mean().round(5)
sec = {m: int(v[m][v[m] == v[m].max()].index.min()) for m in ['XGB', 'MLP']}
json.dump(dict(secilen_agirlik=sec, dogrulama_f1=v.unstack().to_dict()), open(f'{OUT}/iyilestirme_secim.json', 'w'), indent=2)
s = r.groupby(['model', 'agirlik', 'esik_kurali', 'kume'])[['accuracy', 'precision', 'recall', 'f1', 'roc_auc', 'esik']].agg(['mean', 'std'])
s.to_csv(f'{OUT}/iyilestirme_ozet.csv')
print(sec); pd.set_option('display.width', 250)
print(r.groupby(['model', 'agirlik', 'esik_kurali', 'kume'])[['precision', 'recall', 'f1', 'esik']].mean().round(4).to_string())
