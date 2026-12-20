import sys, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
F = sys.argv[1]
steps = ['Veri\n\nKDDTrain+\n(125.973 kayıt)', 'Ön işleme\n\ndifficulty ve sabit\nsütun çıkarılır\nOne-hot kodlama\nlog(1+x) dönüşümü\nStandart ölçekleme',
         'Katmanlı bölme\n\n%80 eğitim\n%20 doğrulama', 'Model eğitimi\n\nLR, DT, RF,\nXGBoost, MLP\nIzgara araması\n(doğrulama kümesi)',
         'Test\n\nKDDTest+\nKDDTest-21', 'Değerlendirme\n\nAccuracy, Precision,\nRecall, F1, ROC-AUC,\nConfusion matrix']
fig, ax = plt.subplots(figsize=(14, 2.6)); ax.axis('off'); ax.set_xlim(0, 14); ax.set_ylim(0, 2.6)
w, gap = 2.0, 0.36
for i, s in enumerate(steps):
    x = 0.1 + i * (w + gap)
    ax.add_patch(FancyBboxPatch((x, 0.3), w, 2.0, boxstyle='round,pad=0.02,rounding_size=0.12', fc='#eef5fd' if i != 3 else '#257de0', ec='#257de0', lw=1.5))
    ax.text(x + w / 2, 1.3, s, ha='center', va='center', fontsize=9, color='white' if i == 3 else '#191919', wrap=True)
    if i < len(steps) - 1:
        ax.annotate('', xy=(x + w + gap - 0.03, 1.3), xytext=(x + w + 0.03, 1.3), arrowprops=dict(arrowstyle='->', color='#666666', lw=1.5))
fig.savefig(f'{F}/sekil_is_akisi.png', dpi=300, bbox_inches='tight')
