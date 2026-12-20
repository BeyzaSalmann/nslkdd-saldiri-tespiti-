"""5 tohum üzerinde eşleştirilmiş t-testi: XGBoost ile diğer modeller (KDDTest+, KDDTest-21).
Kullanım: python nslkdd_istatistik.py <sonuc_klasoru>"""
import sys, pandas as pd
from scipy.stats import ttest_rel
R = sys.argv[1]
r = pd.read_csv(f'{R}/tum_sonuclar.csv')
rows = []
for k in ['KDDTest+', 'KDDTest-21']:
    for met in ['f1', 'recall', 'roc_auc']:
        x = r[(r.kume == k) & (r.model == 'XGB')].set_index('seed')[met]
        for m in ['LR', 'DT', 'RF', 'MLP']:
            y = r[(r.kume == k) & (r.model == m)].set_index('seed')[met].loc[x.index]
            t, p = ttest_rel(x, y)
            rows.append(dict(kume=k, metrik=met, karsilastirma=f'XGB - {m}', ort_fark=(x - y).mean(), t=t, p=p))
out = pd.DataFrame(rows); out.to_csv(f'{R}/istatistik_testleri.csv', index=False)
print(out.round(4).to_string())
