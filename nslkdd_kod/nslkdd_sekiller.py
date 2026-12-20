"""Deney çıktılarından makale şekillerini üretir. Kullanım: python nslkdd_sekiller.py <sonuc_klasoru> <sekil_klasoru>"""
import sys, json
import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
R, F = sys.argv[1], sys.argv[2]
M = ['LR', 'DT', 'RF', 'XGB', 'MLP']
AD = {'LR': 'Lojistik Regresyon', 'DT': 'Karar Ağacı', 'RF': 'Random Forest', 'XGB': 'XGBoost', 'MLP': 'MLP'}
C = dict(zip(M, ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac']))
TXT, TXT2, GRID = '#191919', '#666666', '#e6e6e6'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'axes.edgecolor': TXT2, 'axes.labelcolor': TXT,
                     'xtick.color': TXT2, 'ytick.color': TXT2, 'axes.spines.top': False, 'axes.spines.right': False,
                     'savefig.dpi': 300, 'savefig.bbox': 'tight'})
def tr(x, d=3): return f'{x:.{d}f}'.replace('.', ',')
res = pd.read_csv(f'{R}/tum_sonuclar.csv')

# Şekil: test kümelerinde metrik karşılaştırması (ortalama ± std)
mets = [('accuracy', 'Accuracy'), ('precision', 'Precision'), ('recall', 'Recall'), ('f1', 'F1'), ('roc_auc', 'ROC-AUC')]
fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
for ax, k in zip(axes, ['KDDTest+', 'KDDTest-21']):
    g = res[res.kume == k].groupby('model')
    w = 0.16; x = np.arange(len(mets))
    for i, m in enumerate(M):
        mu = [g.get_group(m)[c].mean() for c, _ in mets]; sd = [g.get_group(m)[c].std() for c, _ in mets]
        ax.bar(x + (i - 2) * w, mu, w - 0.02, yerr=sd, color=C[m], label=AD[m], error_kw=dict(lw=1, ecolor=TXT2, capsize=2))
    ax.set_xticks(x, [n for _, n in mets]); ax.set_title(k, color=TXT); ax.set_ylim(0, 1.05)
    ax.yaxis.grid(True, color=GRID); ax.set_axisbelow(True)
axes[0].set_ylabel('Değer (5 tohum ortalaması)')
fig.legend(*axes[0].get_legend_handles_labels(), ncol=5, loc='upper center', bbox_to_anchor=(0.5, 1.06), frameon=False, fontsize=9)
fig.savefig(f'{F}/sekil_metrik_karsilastirma.png'); plt.close(fig)

# Şekil: confusion matrix (tohum 42, KDDTest+)
cms = json.load(open(f'{R}/confusion_matrix_tohum42.json'))
for k in ['KDDTest+', 'KDDTest-21']:
    fig, axs = plt.subplots(2, 3, figsize=(10.5, 7)); fig.subplots_adjust(wspace=0.12, hspace=0.45)
    axes = axs.ravel(); axes[5].axis('off')
    for ax, m in zip(axes, M):
        cm = np.array(cms[f'{m}|{k}']); n = cm / cm.sum(axis=1, keepdims=True)
        ax.imshow(n, cmap='Blues', vmin=0, vmax=1)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f'{cm[i, j]:,}'.replace(',', '.') + f'\n(%{tr(100 * n[i, j], 1)})', ha='center', va='center',
                        color='white' if n[i, j] > 0.6 else TXT, fontsize=11)
        ax.set_xticks([0, 1], ['Normal', 'Saldırı']); ax.set_yticks([0, 1], ['Normal', 'Saldırı'] if m in ('LR', 'XGB') else ['', ''])
        ax.set_title(AD[m], color=TXT); ax.set_xlabel('Tahmin')
        for s in ax.spines.values(): s.set_visible(False)
    axes[0].set_ylabel('Gerçek'); axes[3].set_ylabel('Gerçek')
    fig.savefig(f'{F}/sekil_confusion_{k.replace("+", "plus").replace("-", "")}.png'); plt.close(fig)

# Şekil: ROC eğrileri
roc = json.load(open(f'{R}/roc_tohum42.json'))
fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
for ax, k in zip(axes, ['KDDTest+', 'KDDTest-21']):
    auc = res[(res.kume == k) & (res.seed == 42)].set_index('model').roc_auc
    for m in M:
        d = roc[f'{m}|{k}']; ax.plot(d['fpr'], d['tpr'], color=C[m], lw=2, label=f'{AD[m]} (AUC = {tr(auc[m])})')
    ax.plot([0, 1], [0, 1], ls='--', color=TXT2, lw=1)
    ax.set_xlabel('Yanlış pozitif oranı'); ax.set_ylabel('Doğru pozitif oranı'); ax.set_title(k, color=TXT)
    ax.grid(True, color=GRID); ax.legend(loc='lower right', frameon=False, fontsize=8)
fig.savefig(f'{F}/sekil_roc.png'); plt.close(fig)

# Şekil: kategori bazlı doğru sınıflandırma oranı (KDDTest+)
cat = pd.read_csv(f'{R}/kategori_sonuclari.csv'); cat = cat[cat.kume == 'KDDTest+']
K = ['normal', 'dos', 'probe', 'r2l', 'u2r', 'yeni']
KA = {'normal': 'Normal', 'dos': 'DoS', 'probe': 'Probe', 'r2l': 'R2L', 'u2r': 'U2R', 'yeni': 'Eğitimde\nolmayan türler'}
nmap = cat.groupby('kategori').n.first()
fig, ax = plt.subplots(figsize=(10, 4)); w = 0.16; x = np.arange(len(K))
for i, m in enumerate(M):
    g = cat[cat.model == m].groupby('kategori').dogru_oran
    ax.bar(x + (i - 2) * w, [g.mean()[k] for k in K], w - 0.02, yerr=[g.std()[k] for k in K], color=C[m], label=AD[m],
           error_kw=dict(lw=1, ecolor=TXT2, capsize=2))
ax.set_xticks(x, [f'{KA[k]}\n(n = {nmap[k]:,})'.replace(',', '.') for k in K]); ax.set_ylim(0, 1.05)
ax.set_ylabel('Doğru sınıflandırma oranı'); ax.yaxis.grid(True, color=GRID); ax.set_axisbelow(True)
ax.legend(ncol=5, loc='upper center', bbox_to_anchor=(0.5, 1.13), frameon=False, fontsize=8)
fig.savefig(f'{F}/sekil_kategori_kddtestplus.png'); plt.close(fig)

# Şekil: özellik önemi (RF, ilk 15)
for m in ['RF', 'XGB']:
    s = pd.read_csv(f'{R}/ozellik_onemi_{m}.csv', index_col=0).onem.head(15)[::-1]
    fig, ax = plt.subplots(figsize=(6, 4.5)); ax.barh(s.index, s.values, color=C[m], height=0.7)
    ax.set_xlabel('Ortalama önem (5 tohum)'); ax.xaxis.grid(True, color=GRID); ax.set_axisbelow(True)
    fig.savefig(f'{F}/sekil_ozellik_onemi_{m}.png'); plt.close(fig)

# Şekil: MLP kayıp eğrisi (tohum 42)
e = json.load(open(f'{R}/mlp_egri.json'))
fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
axes[0].plot(range(1, len(e['loss']) + 1), e['loss'], color=C['MLP'], lw=2); axes[0].set_ylabel('Eğitim kaybı (log-loss)')
axes[1].plot(range(1, len(e['val_score']) + 1), e['val_score'], color=C['LR'], lw=2); axes[1].set_ylabel('İç doğrulama accuracy')
for ax in axes: ax.set_xlabel('Epok'); ax.grid(True, color=GRID)
fig.savefig(f'{F}/sekil_mlp_egrileri.png'); plt.close(fig)
print('ok')

# Şekil: RF ve XGBoost özellik önemi yan yana (ilk 10)
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for ax, m, bas in zip(axes, ['RF', 'XGB'], ['Random Forest (safsızlık azalması)', 'XGBoost (kütüphane varsayılan önem ölçütü)']):
    s = pd.read_csv(f'{R}/ozellik_onemi_{m}.csv', index_col=0).onem.head(10)[::-1]
    ax.barh(s.index, s.values, color=C[m], height=0.7); ax.set_title(bas, color=TXT, fontsize=10)
    ax.set_xlabel('Ortalama önem (5 tohum)'); ax.xaxis.grid(True, color=GRID); ax.set_axisbelow(True)
fig.subplots_adjust(wspace=0.55); fig.savefig(f'{F}/sekil_ozellik_onemi_karsilastirma.png'); plt.close(fig)
