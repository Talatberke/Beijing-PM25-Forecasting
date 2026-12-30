# Beijing PM2.5 hava kalitesi tahmini

2010–2014 Beijing PM2.5 veri setindeki saatlik ölçümlerle bir saat sonraki PM2.5 konsantrasyonunun (µg/m³) tahmini. Dört PyTorch modeli aynı zaman sıralı bölme ve aynı giriş pencereleriyle karşılaştırılmıştır.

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
| `run_all.py` | Eğitim ve görselleri sırasıyla üretir |
| `visualize.py` | Veri, mimari, loss, tahmin, metrik ve attention grafikleri |
| `verify.py` | Veri bölme, model şekilleri ve kayıtlı metriklerin doğrulanması |
| `data/` | Kaynak CSV ve veri atfı |
| `results/` | Gerçek eğitim geçmişi, test tahminleri ve karşılaştırma |
| `figures/` | Raporun grafiklerinin okunabilir PNG dosyaları |
| `models/` | En iyi doğrulama epoch'unda kaydedilen PyTorch ağırlıkları |
| `report/` | Final raporu |

R², MAE, RMSE, MAPE ve standartlaştırılmış hedef üzerinde test MSE karşılaştırılmıştır. MAPE'nin paydası sıfır olan gerçek hedefler yalnızca MAPE hesabından çıkarılır.

## Yeniden üretilebilirlik

Rastgelelik tohumu 42; CPU (CNN ve LSTM: 3 thread; GRU ve hibrit: 1 thread), PyTorch deterministik işlemleri ve eğitime özel karıştırma kullanılır. Donanım ve kütüphane sürümlerine göre küçük sayısal farklar olabilir. Test dönemi model seçimi veya erken durdurmada kullanılmaz. Her tahminde önceki saatlerin gerçek gözlemleri kullanılır; bu bir saatlik kayan tahmindir, çok adımlı özyinelemeli tahmin değildir.

## Deney sonuçları (2014 test dönemi)

8.491 ortak test penceresi üzerinde ölçülen değerler:

| Model | R² ↑ | MAE ↓ (µg/m³) | RMSE ↓ (µg/m³) | MAPE ↓ (%) | Test loss (MSE) ↓ |
|---|---:|---:|---:|---:|---:|
| CNN | 0,9474 | 12,51 | 21,37 | 24,43 | 0,05733 |
| LSTM | **0,9528** | **11,38** | **20,26** | **20,49** | **0,05151** |
| GRU | 0,9516 | 11,54 | 20,51 | 21,18 | 0,05279 |
| CNN–GRU–Attention | 0,9515 | 12,13 | 20,53 | 23,24 | 0,05292 |

LSTM, bu deneyin test döneminde en düşük hatayı verdi. Hibrit ağ CNN'den daha düşük RMSE elde etti; ancak LSTM'yi geçmedi. Sonuçlar yalnızca tanımlanan tek saatlik tahmin, veri bölmesi ve hiperparametreler için geçerlidir.

![Dört modelin sonuçları](figures/07_metric_comparison.png)

- [Final raporu (PDF)](report/Beijing_PM25_Rapor.pdf)
- [Düzenlenebilir Word raporu (DOCX)](report/Beijing_PM25_Rapor.docx)
- [Tam metrik tablosu (CSV)](results/comparison.csv)
- [Doğrulama çıktısı](results/verification.txt)

Raporu yeniden üretmek için eğitim ve görselleştirme tamamlandıktan sonra `python report/build_report.py` komutunu çalıştırın. Eğitim kesintiye uğrarsa ilgili model dosyasını `--resume` seçeneğiyle tekrar çalıştırabilirsiniz.
