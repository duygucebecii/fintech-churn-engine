# Fintech Risk & Churn Intelligence Engine

Banka müşterilerinin hizmeti bırakma (churn) riskini tahmin eden, kararlarını SHAP ile
açıklayan ve FastAPI + Docker ile servis olarak sunan uçtan uca bir makine öğrenmesi projesi.

## Veri
Kaggle'daki [Predicting Churn for Bank Customers](https://www.kaggle.com/datasets/adammaus/predicting-churn-for-bank-customers/data)
veri seti (`Churn_Modelling.csv`): 10.000 müşteri, 14 sütun, hedef değişken `Exited`.
Sınıf dağılımı yaklaşık %80 kalan / %20 ayrılan. Veri büyük olasılıkla sentetiktir
(düzgün maaş dağılımı, bazı segmentlerde %100 churn), bu yüzden sonuçlar gerçek banka
verisine doğrudan genellenmemelidir.

Veri repoya eklenmemiştir. Notebook'ları çalıştırmak için dosyayı yukarıdaki sayfadan indirip
`data/raw/Churn_Modelling.csv` yoluna yerleştirin. Notebook'lar bu dosyayı okuyup
`data/processed/churn_clean.csv` üretir.

## Yöntem
| Aşama | Notebook | İçerik |
|---|---|---|
| Veri inceleme ve temizlik | `01_data_inspection_and_cleaning` | Eksik/tekrar kontrolü, hassas ve işe yaramaz sütunların çıkarılması |
| EDA | `02_eda` | Churn ile ilişkiler, `NumOfProducts` için U şeklinde ilişki |
| Özellik mühendisliği | `03_feature_engineering` | One-hot encoding, `zero_balance`, stratified split |
| Baseline modeller | `04_baseline_models` | Dummy ve Lojistik Regresyon |
| XGBoost | `05_xgboost` | Model karşılaştırması |
| Açıklanabilirlik | `06_shap` | SHAP özet ve tekil müşteri analizi |

`Surname` sütunu, etnik köken için proxy olabileceği ve adil kredi/ayrımcılık riski taşıdığı için
modelden çıkarıldı.

## Sonuçlar (test seti, 2.000 müşteri)
| Metrik | Dummy | Lojistik Regresyon | XGBoost |
|---|---|---|---|
| ROC-AUC | 0.5000 | 0.7745 | 0.8703 |
| PR-AUC | 0.2035 | 0.4793 | 0.7188 |
| Precision (eşik 0.5) | 0.0000 | 0.5859 | 0.7866 |
| Recall (eşik 0.5) | 0.0000 | 0.1843 | 0.4889 |

Eşik 0.5'te XGBoost, ayrılan müşterilerin yaklaşık yarısını yakalıyor (Recall 0.49) ve verdiği
uyarıların yaklaşık %79'u doğru çıkıyor (Precision 0.79).

PR-AUC için rastgele sıralama seviyesi taban orandır (0.2035). XGBoost, Lojistik Regresyon'a göre
belirgin biçimde daha iyi sıralama yapıyor.

**SHAP bulguları:** En etkili özellikler `Age`, `NumOfProducts` ve `IsActiveMember`. Yaş arttıkça
risk artıyor, aktif olmayan ve Almanya'daki müşteriler daha riskli. `NumOfProducts` ile ilişki
doğrusal değil (2 ürün en düşük risk, 3-4 ürün çok yüksek risk) ve ağaç tabanlı model bunu yakalıyor.

## API
`POST /predict` ham müşteri bilgisini alır, doğrular, modelin beklediği özelliklere çevirir ve
ayrılma olasılığını döndürür.

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"CreditScore":585,"Geography":"France","Gender":"Male","Age":36,"Tenure":5,
       "Balance":0,"NumOfProducts":2,"HasCrCard":1,"IsActiveMember":0,"EstimatedSalary":80000}'
```

Geçersiz girdiler (örneğin `Age: -5`) model çalışmadan 422 ile reddedilir. Etkileşimli
dokümantasyon: `http://127.0.0.1:8000/docs`.

## Proje yapısı
```
fintech-churn-engine/
├── notebooks/      # Analiz ve modelleme (veri inceleme → SHAP)
├── app/            # FastAPI servisi (main.py, schemas.py)
├── models/         # Eğitilmiş XGBoost modeli ve sütun listesi
├── Dockerfile      # Servisin konteyner tarifi
└── requirements.txt
```

## Çalıştırma
**Docker ile:**
```bash
docker build -t churn-api .
docker run -p 8000:8000 churn-api
```

**Yerel olarak:**
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m uvicorn app.main:app --reload
```

## Sınırlamalar
- Hiperparametreler elle seçildi, optimizasyon yapılmadı.
- Karar eşiği 0.5 olarak sabit. Gerçek kullanımda kampanya bütçesi ve müşteri değerine göre,
  doğrulama setinde belirlenmelidir.
- Model tek bir train/test ayrımıyla değerlendirildi, çapraz doğrulama yapılmadı.
- Veri sentetik olabilir.