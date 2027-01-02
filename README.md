# Beijing PM2.5 hava kalitesi tahmini

2010–2014 Beijing PM2.5 veri setindeki saatlik ölçümlerle bir saat sonraki PM2.5 konsantrasyonunun (µg/m³) tahmini. Dört PyTorch modeli ve eğitim gerektirmeyen Persistence (son gözlem) temeli aynı zaman sıralı bölme ve aynı giriş pencereleriyle karşılaştırılmıştır.

## Veri

[UCI Beijing PM2.5 Data](https://archive.ics.uci.edu/dataset/381/beijing%2Bpm2%2B5%2Bdata), Chen, S. (2015), DOI: [10.24432/C5JS49](https://doi.org/10.24432/C5JS49). Veri seti Creative Commons Attribution 4.0 International (CC BY 4.0) lisanslıdır. Orijinal CSV değişmeden sunulmuştur; işlenmiş örnekler çalışma sırasında oluşturulur. Kaynağın veri lisansı kodun lisansından bağımsızdır.

- 43.824 saatlik kayıt, 2.067 eksik PM2.5 ölçümü.
- 24 saatlik 15 özellik → sonraki saatin PM2.5 değeri.
- Eğitim: 2010–2012; doğrulama: 2013; test: 2014. Hedef tarihi bölmeyi belirler.
- Eksik giriş PM2.5 en fazla 3 saat önceki değerle doldurulur; daha uzun boşluk içeren pencereler ve eksik hedefler çıkarılır. Ölçekleyiciler yalnızca eğitim döneminden öğrenilir.
- 64 gizli birim, dropout 0,2, Adam (0,001), batch 128, maksimum 50 epoch, patience 7; en düşük doğrulama MSE'si olan ağırlıklar geri yüklenir.

## Kurulum

Python 3.12 ile test edildi. PyTorch kurulumu için işletim sisteminize uygun [resmî kurulum komutunu](https://pytorch.org/get-started/locally/) kullanabilirsiniz.

```bash
python -m pip install -r requirements.txt
python run_all.py
```

Her model ayrıca tek başına çalıştırılabilir:

```bash
python cnn.py
python lstm.py
python gru.py
python hybrid_attention.py
python baseline.py
python visualize.py
```

## Dosyalar

| Dosya | Görev |
|---|---|
| `cnn.py` | 1B CNN, iki evrişim katmanı |
| `lstm.py` | LSTM ve son gizli durum |
| `gru.py` | GRU ve son gizli durum |
| `hybrid_attention.py` | CNN → GRU → zamansal attention → regresyon |
| `common.py` | Veri hazırlama, ortak eğitim, erken durdurma ve metrikler |
| `baseline.py` | t−1 saatindeki son geçerli PM2.5 ölçümünü t için kullanır |
| `run_all.py` | Eğitim, baseline ve görselleri sırasıyla üretir |
| `visualize.py` | Veri, mimari, loss, tahmin, metrik ve attention grafikleri |
| `verify.py` | Veri bölme, model şekilleri ve kayıtlı metriklerin doğrulanması |
| `data/` | Kaynak CSV ve veri atfı |
| `results/` | Gerçek eğitim geçmişi, test tahminleri ve karşılaştırma |
| `figures/` | Raporun grafiklerinin okunabilir PNG dosyaları |
| `models/` | En iyi doğrulama epoch'unda kaydedilen PyTorch ağırlıkları |
| `report/` | Final raporu |

R², MAE, RMSE, MAPE ve standartlaştırılmış hedef üzerinde test MSE karşılaştırılmıştır. Tahminler orijinal µg/m³ ölçeğine döndürüldükten sonra fiziksel alt sınır olan 0 µg/m³'e kırpılır (`max(0, tahmin)`). `predicted_raw` ham çıktıyı, `predicted` kırpılmış çıktıyı saklar. Güncel ölçütler kırpılmış tahminler üzerinden, `raw_` ölçütler ham tahminler üzerinden hesaplanır; negatif sayıları ve minimumlar da kaydedilir. MAPE'nin paydası sıfır olan gerçek hedefler yalnızca MAPE hesabından çıkarılır.

## Yeniden üretilebilirlik

Rastgelelik tohumu 42; CPU (CNN ve LSTM: 3 thread; GRU ve hibrit: 1 thread), PyTorch deterministik işlemleri ve eğitime özel karıştırma kullanılır. Donanım ve kütüphane sürümlerine göre küçük sayısal farklar olabilir. Test dönemi model seçimi veya erken durdurmada kullanılmaz. Her tahminde önceki saatlerin gerçek gözlemleri kullanılır; bu bir saatlik kayan tahmindir, çok adımlı özyinelemeli tahmin değildir.

## Deney sonuçları (2014 test dönemi)

8.491 ortak test penceresi üzerinde ölçülen değerler:

| Model | R² ↑ | MAE ↓ (µg/m³) | RMSE ↓ (µg/m³) | MAPE ↓ (%) | Test loss (MSE) ↓ |
|---|---:|---:|---:|---:|---:|
| Persistence | 0,9440 | 11,96 | 22,05 | 20,33 | 0,06107 |
| CNN | 0,9474 | 12,50 | 21,37 | 24,39 | 0,05733 |
| LSTM | **0,9528** | **11,38** | **20,25** | **20,45** | **0,05147** |
| GRU | 0,9518 | 11,52 | 20,47 | 20,98 | 0,05259 |
| CNN–GRU–Attention | 0,9515 | 12,13 | 20,53 | 23,22 | 0,05289 |

Persistence RMSE = 22,0542 µg/m³, LSTM ham RMSE = 20,2558 µg/m³; ham RMSE bazındaki göreli iyileşme **%8,15** (bir ondalıkta **%8,2**). Kırpma sonrasındaki kesin metrikler `results/*_metrics.json` ve `results/comparison.csv` içindedir. LSTM, bu deneyin test döneminde en düşük RMSE'yi verdi. Hibrit ağ CNN'den daha düşük RMSE elde etti; ancak LSTM'yi geçmedi. Sonuçlar yalnızca tanımlanan tek saatlik tahmin, veri bölmesi ve hiperparametreler için geçerlidir.

![Dört modelin sonuçları](figures/07_metric_comparison.png)

![Baseline ve dört modelin RMSE karşılaştırması](figures/12_baseline_comparison.png)

**Fiziksel geçerlilik:** Ham test tahminlerinin CNN'de 15'i (en düşük −4,31), LSTM'de 10'u (−23,96), GRU'da 34'ü (−54,26) ve hibritte 7'si (−20,24) negatiftir. Sıfıra kırpma bu sonuçları fiziksel olarak geçerli aralığa taşır, ancak modelin ham hata dağılımını gizlememek için ayrı sütunda korunur.

- [Final raporu (PDF)](report/Beijing_PM25_Rapor.pdf)
- [Düzenlenebilir Word raporu (DOCX)](report/Beijing_PM25_Rapor.docx)
- [Tam metrik tablosu (CSV)](results/comparison.csv)
- [Doğrulama çıktısı](results/verification.txt)

Raporu yeniden üretmek için eğitim ve görselleştirme tamamlandıktan sonra `python report/build_report.py` komutunu çalıştırın. Eğitim kesintiye uğrarsa ilgili model dosyasını `--resume` seçeneğiyle tekrar çalıştırabilirsiniz.
