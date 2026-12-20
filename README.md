# NSL-KDD ile Ağ Saldırı Tespiti: Makine Öğrenmesi Modellerinin Karşılaştırılması

Uygulamalı Veri Bilimi dersi kapsamında hazırlanan makalenin deney kodları ve çıktılarıdır.
Görev: ağ bağlantılarının normal / saldırı olarak ikili sınıflandırılması.
Modeller: Lojistik Regresyon, Karar Ağacı, Random Forest, XGBoost (ana model), MLP.

## Veri
Veri dosyaları bu depoya eklenmemiştir. https://github.com/defcom17/NSL_KDD adresinden şu dosyaları indirip `data/` klasörüne koyun:
`KDDTrain+.txt`, `KDDTest+.txt`, `KDDTest-21.txt`, `Field Names.csv`, `Attack Types.csv`

## Çalıştırma
```bash
pip install -r requirements.txt
cd nslkdd_kod
python nslkdd_deney.py ../data results          # 5 model, ızgara araması, 5 tohum
python nslkdd_iyilestirme.py ../data results    # karar eşiği ve sınıf ağırlığı denemeleri
python nslkdd_istatistik.py results             # XGBoost ile diğer modeller arasında eşleştirilmiş t-testi
python nslkdd_sekiller.py results figures       # makale şekilleri
python nslkdd_akis.py figures                   # iş akışı şeması
```

## İçerik (`nslkdd_kod/`)
- `nslkdd_deney.py`: ön işleme, hiperparametre araması, 5 tohumla eğitim ve test
- `nslkdd_iyilestirme.py`: XGBoost ve MLP için eşik ayarı ve sınıf ağırlığı denemeleri (seçimler yalnızca doğrulama kümesiyle)
- `nslkdd_istatistik.py`: 5 tohum üzerinde eşleştirilmiş t-testi (XGBoost ile diğer modeller)
- `nslkdd_sekiller.py`, `nslkdd_akis.py`: şekil üretimi
- `results/`: makaledeki tüm sayıların kaynağı olan ham çıktılar
- `figures/`: makale şekilleri
- `sonuclar_ozeti.md`: sonuç tablolarının özeti

Rastgele tohumlar: 42, 7, 123, 2024, 31415.
