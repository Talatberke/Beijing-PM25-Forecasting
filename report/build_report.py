"""Raporu gerçek deney sonuçlarından PDF ve DOCX olarak oluşturur."""
import json
from pathlib import Path
import pandas as pd
import numpy as np
from PIL import Image as PILImage
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image, PageBreak, Table, TableStyle
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib import colors
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.pagesizes import A4
from docx import Document
from docx.shared import Cm, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from xml.sax.saxutils import escape

ROOT=Path(__file__).resolve().parents[1]
R=ROOT/'results'; F=ROOT/'figures'; OUT=ROOT/'report'
names=['CNN','LSTM','GRU','Hybrid']
data=json.loads((R/'data_summary.json').read_text())
M={n:json.loads((R/f'{n}_metrics.json').read_text()) for n in names}
baseline=json.loads((R/'Persistence_metrics.json').read_text())
improvement=100*(baseline['raw_RMSE']-M['LSTM']['raw_RMSE'])/baseline['raw_RMSE']
pretty=lambda n:'Hibrit' if n=='Hybrid' else n
best=min(names,key=lambda n:M[n]['RMSE'])
bestmae=min(names,key=lambda n:M[n]['MAE'])
bestmape=min(names,key=lambda n:M[n]['MAPE'])
h=M['Hybrid']; strongest=min(names[:3],key=lambda n:M[n]['RMSE'])
delta=(h['RMSE']-M[strongest]['RMSE'])/M[strongest]['RMSE']*100
fmt=lambda x,nd=2:f'{x:.{nd}f}'.replace('.',',')
comparison=f"Hibrit ağın RMSE değeri, klasik modeller içinde en düşük RMSE'ye sahip {strongest} modeline göre %{fmt(abs(delta))} {'daha yüksek' if delta>0 else 'daha düşük' if delta<0 else 'aynı düzeydedir'}. "
graphs={p.stem:p for p in F.glob('*.png')}
attention=np.load(R/'Hybrid_attention.npy').mean(axis=0)
peak_hour=int(attention.argmax())-24
peak_weight=float(attention.max())
histories={n:pd.read_csv(R/f'{n}_history.csv') for n in names}
gaps={n:float(histories[n].loc[histories[n].epoch==M[n]['best_epoch'],'val_loss'].iloc[0]-histories[n].loc[histories[n].epoch==M[n]['best_epoch'],'train_loss'].iloc[0]) for n in names}
gap_text=', '.join(f'{pretty(n)}: {fmt(gaps[n],4)}' for n in names)

P=lambda s:('p',s)
H=lambda s:('h',s)
G=lambda n,cap,height=190:('g',n,cap,height)
T=lambda rows:('t',rows)
pages=[]
title='Beijing PM2.5 Hava Kalitesi Tahmini'
subtitle='Çok değişkenli zaman serilerinde CNN, LSTM, GRU ve CNN–GRU–Attention karşılaştırması'
pages.append(('cover',[
 H('Manisa Celal Bayar Üniversitesi'),
 P('Veri Bilimi ve Analitiği Bölümü | Derin Öğrenme Final Projesi'),
 H(title),P(subtitle),P('Talha Berke Durğut  •  Ders sorumlusu: Orkun Teke'),P('2026–2027 Güz Dönemi'),
 H('Öz'),
 P(f"Bu çalışmada Beijing’de 2010–2014 yılları arasındaki saatlik PM2.5 ve meteoroloji kayıtları kullanılarak bir sonraki saatin PM2.5 konsantrasyonu tahmin edilmiştir. 43.824 satırlık orijinal veriden 23.417 eğitim, 8.558 doğrulama ve 8.491 test penceresi oluşturulmuştur. CNN, LSTM ve GRU modelleri ile CNN, GRU ve zamansal attention katmanlarını birleştiren hibrit ağ aynı veri üzerinde PyTorch ile eğitilmiştir. Durdurma ve ağırlık seçimi doğrulama kaybına göre yapılmıştır. 2014 test döneminde en düşük RMSE {pretty(best)} modelinde {fmt(M[best]['RMSE'])} µg/m³, en düşük MAE {pretty(bestmae)} modelinde {fmt(M[bestmae]['MAE'])} µg/m³ olarak ölçülmüştür. Hibrit modelin R² değeri {fmt(h['R2'],4)}, RMSE değeri {fmt(h['RMSE'])} µg/m³ olmuştur. Persistence tahmininin RMSE'si {fmt(baseline['RMSE'])} µg/m³ olup LSTM'nin ham RMSE iyileşmesi %{fmt(improvement,1)}'dir. Modellerin fiziksel olarak geçersiz negatif çıktıları sıfıra kırpılarak değerlendirilmiştir. {comparison}"),
 P('Anahtar kelimeler: PM2.5, zaman serisi, PyTorch, CNN, GRU, zamansal dikkat, hava kalitesi.'),
 H('İçindekiler'),
 T([['Bölüm','Sayfa'],['1. Problem tanımı','2'],['2. Literatür taraması','3'],['3. Veri seti ve keşif','4–5'],['4. Ön işleme ve özellik mühendisliği','6'],['5. Pencereleme ve veri bölme','7'],['6. Mimari ve attention','8–9'],['7. Eğitim ve model değerlendirmesi','10–12'],['8. Sonuç, kod listesi, kaynakça','13–14']])]))
pages.append(('1. Problem tanımı',[
 P('PM2.5, aerodinamik çapı 2,5 mikrometre veya daha küçük parçacıklardan oluşur. Havadaki konsantrasyonu meteoroloji ve emisyon koşullarıyla birlikte değişir. Saatlik tahmin, yakın gelecekteki değişimin izlenmesi için değerlidir. Ancak bir saatteki ölçüm, komşu saatlerin ölçümüyle ilişkili olduğundan gözlemler bağımsız değildir. Rastgele ayırma, yakın zamanlardaki örnekleri eğitim ve teste dağıtarak performansın olduğundan iyi görünmesine yol açabilir.'),
 H('Araştırma sorusu'),
 P('Geçmiş 24 saatlik PM2.5 ve meteoroloji gözlemlerinden bir sonraki saatin PM2.5 değerini tahmin ederken CNN, LSTM ve GRU modellerinden hangisi düşük tahmin hatası verir? CNN’in kısa süreli örüntü çıkarma becerisini GRU’nun ardışık durumları ve zamansal attention ağırlıklarıyla birleştirmek hatayı azaltır mı?'),
 P('Hedef tek bir sürekli nicel değerdir (µg/m³). Problem regresyondur; sınıflandırma doğruluğu, precision veya mAP gibi metrikler uygulanmamıştır. Bir modelin gelecekteki gözleme sahip olması mümkün değildir. Bu nedenle t anındaki hedef, t−24 ile t−1 arasındaki gözlemler üzerinden hesaplanır. 2014 test dönemi zaman açısından eğitim ve doğrulamadan sonra gelir.'),
 H('Deney kapsamı'),
 P('Dört model eşit hedef tarihleri ve ortak veri ön işleme akışıyla değerlendirilmiştir. Model kapasitesi birebir eşit değildir; parametre sayıları ayrıca raporlanmıştır. Bir saatlik tahmin sürecinde ölçümlerin saatlik güncellendiği varsayılır. Bu çalışma 24 saatlik ileri tahmin veya bütün Beijing kentini temsil eden bir hava kalitesi haritası değildir.'),
 T([['Karar','Bu çalışmadaki karşılığı'],['Hedef','Bir saat sonraki PM2.5 (µg/m³)'],['Girdi','24 saat × 15 özellik'],['Kapsam','2010–2014, tek zaman serisi'],['Ana hata ölçütleri','RMSE, MAE, R², MAPE'],['Model seçimi','2013 doğrulama MSE’si']])]))
pages.append(('2. Literatür taraması',[
 P('Aşağıdaki çalışmalar PM2.5 tahmininde meteorolojik girdilerin, ardışık modellerin ve attention mekanizmasının nasıl kullanıldığına ilişkin farklı deneyler sunar. Raporlanan bulgular ilgili yazarlara aittir; veri bölmeleri ve tahmin ufukları farklı olduğundan bu proje ile sayısal bir yarışma olarak değerlendirilmemiştir.'),
 H('Huang ve Kuo (2018) [2]'),
 P('APNet adlı CNN–LSTM modeli, Beijing’in 2010–2014 saatlik verisinde önceki 24 saatlik PM2.5, birikimli rüzgâr hızı ve yağış süresinden bir saat sonraki hedefi tahmin eder. CNN ile özellik çıkarımını LSTM ile zamansal modellemeye bağlar; MAE ve RMSE dahil ölçütlerle klasik yöntemlere karşı üstünlük bildirir. Bu projede aynı bir saatlik tahmin ufku kullanılmış, meteorolojik özellikler genişletilmiştir.'),
 H('Li ve diğerleri (2020) [3]'),
 P('Taiyuan’daki istasyon verileri üzerinde CNN, LSTM ve attention kullanılarak farklı gelecek zaman aralıkları için PM2.5 tahmini yapılmıştır. Attention, geçmiş gizli durumların ağırlıklarını öğrenir. Yazarlar birçok ufukta daha düşük hata raporlamış; emisyon bilgilerinin eksikliğini sınırlılık olarak belirtmiştir. Burada GRU çıktılarının zamansal ağırlıklandırılması benzer bir fikrin tek istasyonlu, tek adımlı uygulamasıdır.'),
 H('Bekkar ve diğerleri (2021) [4]'),
 P('Beijing hava kirliliğini tahmin etmek için CNN–LSTM dahil derin ağları karşılaştırmıştır. Meteorolojik ve hava kalitesi kayıtlarının zaman bağımlılıklarını modellemenin önemini gösterir. Çalışmadaki LSTM ve GRU gibi tekrarlayan ağlar, bu projenin temel modellerinin seçilmesine dayanak sağlar.'),
 H('Cui ve diğerleri (2023) [5]'),
 P('Atmosferik PM2.5 tahmininde Transformer ile CNN–LSTM–attention mimarilerini aynı araştırma çerçevesinde değerlendirmiştir. MAE, MSE ve R² kullanarak kirletici ve meteorolojik değişkenler arasındaki zamansal ilişkileri karşılaştırır. Bu çalışma attention kullanımının tek başına üstünlük garantisi olmadığını hatırlatır.'),
 H('Zhang ve Zhang (2023) [6]'),
 P('Beijing ve Taizhou verilerinde seyrek attention tabanlı Transformer ağıyla tek ve çok adımlı tahminleri incelemiştir. Beijing için tek adımda RMSE 19,04 ve MAE 11,13 µg/m³ bildirmiştir. Buradaki attention tam bir Transformer değildir: GRU durumlarının tek öğrenilebilir skaler skorla ağırlıklandırılmasıdır.'),
 P('Literatürden çıkarım: geçmiş kirlilik ve meteoroloji birlikte kullanılmalı; pencere ile tahmin ufku açıkça tanımlanmalı ve attention katkısı bağımsız temel modellerle test edilmelidir.')]))
pages.append(('3. Veri seti ve değişkenler',[
 P('Veri, UCI Machine Learning Repository, Beijing PM2.5 Data (ID 381) kaynağından alınmıştır [1]. Orijinal dosya PRSA_data_2010.1.1-2014.12.31.csv olarak saklanmıştır. 1 Ocak 2010 00:00 ile 31 Aralık 2014 23:00 arasında 43.824 eşit aralıklı saatlik satır vardır. Zaman damgası year/month/day/hour alanlarından üretilmiş, yinelenen saat olmadığı ve ardışık farkların bir saat olduğu doğrulanmıştır.'),
 T([['Sütun','Açıklama','İşlem'],['No','Satır numarası','Model dışı'],['year, month, day, hour','Takvim ve saat','Zaman indeksi / döngü'],['pm2.5','PM2.5 yoğunluğu, µg/m³','Geçmiş girdi ve hedef'],['DEWP','Çiy noktası, °C','Ölçekleme'],['TEMP','Sıcaklık, °C','Ölçekleme'],['PRES','Basınç, hPa','Ölçekleme'],['cbwd','Birleşik rüzgâr yönü','One-hot'],['Iws','Birikimli rüzgâr hızı, m/s','Ölçekleme'],['Is','Birikimli kar saatleri','Ölçekleme'],['Ir','Birikimli yağmur saatleri','Ölçekleme']]),
 H('Ölçüm kapsamı'),
 P('PM2.5 dışındaki alanlarda eksik değer bulunmamıştır. PM2.5 için 41.757 ölçüm gözlenmiş ve 2.067 kayıt (%4,72) eksik kalmıştır. Gözlenen değerlerin ortalaması 98,61, medyanı 72 ve standart sapması 92,05 µg/m³’tür; aralık 0–994 µg/m³’tür. İki ölçüm sıfırdır. Sıfır değeri, eksik veri ile aynı anlama gelmediği için korunmuştur.'),
 G('02_missing_hourly','Şekil 1. Orijinal ölçümlerde eksiklikler ve saatlik ortalama.',190),
 P('Rüzgâr yönünün dört kategorisi NE (4.997), NW (14.150), SE (15.290) ve cv (9.387) biçimindedir. Bunlar arasında sayısal büyüklük sıralaması tanımlanamaz.')]))
pages.append(('3.1. Keşifsel veri analizi',[
 G('01_pm25_series_distribution','Şekil 2. Günlük ortalama ve gözlenen saatlik konsantrasyon dağılımı.',240),
 P('PM2.5 dağılımının sağ kuyruğu uzundur; ortalama medyandan yüksektir. Yüksek kirlilik saatleri hedef probleminin bir parçasıdır. Yalnızca büyük oldukları için uç değerlerin kaldırılması fiziksel olarak önemli olayları modelin eğitiminden ve değerlendirmeden çıkarmış olurdu. Bu nedenle ölçümlerde kırpma veya keyfi aykırı değer temizliği yapılmamıştır.'),
 G('03_correlation','Şekil 3. Ham değişkenler arasındaki ikili Pearson korelasyonları.',210),
 P('PM2.5 ile birikimli rüzgâr hızı arasındaki Pearson korelasyonu −0,25; sıcaklık ve çiy noktası arasında 0,82, sıcaklık ve basınç arasında −0,83’tür. Korelasyon yalnızca doğrusal ilişkiyi gösterir; gecikmeli etkileri ve nedenselliği açıklamaz. Grafikte ilişkili meteorolojik değişkenlerin bulunması, tümünün modelden atılmasını gerektirmez. Derin ağ, girişlerden ortak temsil öğrenebilir. Korelasyon grafiği betimleyicidir ve test setine göre özellik seçimi yapılmamıştır.')]))
pages.append(('4. Ön işleme ve özellik mühendisliği',[
 H('Eksik değer stratejisi'),
 P('Eksiklikler 214 kesintili dönem oluşturur; en uzun boşluk 155 saattir. Satırları doğrudan kaldırmak, birbirinden birkaç saat uzak iki ölçümü yan yana getirip zaman farkını bozardı. Bu yüzden saatlik tablo korunmuş; sadece geçmiş PM2.5 girdisindeki boşluklara önceki gözlenen değer en fazla üç ardışık saat boyunca taşınmıştır. Dördüncü saatten itibaren boşluk korunur. Uzun boşluğu içeren pencere dışarıda bırakılır. Hedef PM2.5 hiçbir zaman doldurulmaz. İleri yönlü taşıma gelecekteki ölçümü kullanmadığı için doğrusal çift yönlü enterpolasyona göre tahmin senaryosuna uygundur.'),
 H('Zaman ve kategoriler'),
 P('Rüzgâr yönü dört one-hot sütunuyla kodlanmıştır (NE, NW, SE, cv). Saatin 23’ten 0’a dönmesi ve yıl başındaki döngüsel geçiş nedeniyle saat ve yıl içindeki gün sinüs/kosinüs ile temsil edilmiştir: sin(2πh/24), cos(2πh/24); sin(2πd/Y), cos(2πd/Y). d sıfır tabanlı gün, Y ise o yılın 365 veya 366 günüdür. Böylece 23:00 ve 00:00 benzer döngüsel değerlere sahip olur. No ve ham takvim numaraları girdiden çıkarılmıştır.'),
 T([['Özellik grubu','Sayı'],['Geçmiş PM2.5','1'],['DEWP, TEMP, PRES, Iws, Is, Ir','6'],['Rüzgâr one-hot','4'],['Saat sin/cos, mevsim sin/cos','4'],['Toplam','15']]),
 H('Standardizasyon'),
 P('Ölçekler farklı olduğundan eğitim dönemi girdilerinin ortalaması ve standart sapması ile z = (x − μ) / σ uygulanmıştır. Girdi ölçekleyicisi, 2010–2012 dönemindeki tam veya kurala göre tamamlanmış satırlarda; hedef ölçekleyicisi, bu dönemde gözlenen PM2.5 değerlerinde öğrenilir. Doğrulama ve test için yeniden fit edilmez. Tahminler metriklerden önce µg/m³ ölçeğine döndürülür. Eğitim hedefinin ortalaması 97,82 ve standart sapması 89,25 µg/m³’tür.'),
 P('Üç saatlik sınır ve 24 saatlik pencere, gerçek geçmişi koruma ile örnek kaybı arasındaki gerekçeli tercihlerdir; alternatif değerler üzerinde tam bir hiperparametre araması yapılmamıştır.')]))
pages.append(('5. Zaman sıralı bölme ve pencereleme',[
 G('04_split_windows','Şekil 4. Kronolojik veri bölme ve tek adımlı pencereleme.',220),
 T([['Bölüm','Tarih','Ham saat','Kullanılan pencere'],['Eğitim','2010–2012','26.304','23.417'],['Doğrulama','2013','8.760','8.558'],['Test','2014','8.760','8.491']]),
 P('Ham zaman aralığı yaklaşık %60 eğitim, %20 doğrulama ve %20 test olarak ayrılır. Eğitim üç tam yılı içerdiği için mevsimlerin birkaç kez görülmesini sağlar. Doğrulama ve testin her biri ayrı tam yıl olduğundan kış ve yaz koşulları her ikisinde de bulunur.'),
 P('24 saatlik pencere bir günlük döngüyü içerir ve 15 özellik ile 360 giriş değerinden oluşur. Kaydırma adımı bir saattir. Her hedef t için X = [x(t−24), …, x(t−1)] ve y = PM2.5(t) oluşturulur. Pencerenin hedef tarihi hangi bölüme ait olduğunu belirler. Örneğin 1 Ocak 2014 hedefi için Aralık 2013’ün son 24 saati kullanılabilir; bunlar tahmin anında zaten geçmiş gözlemlerdir. Hedef saatin ölçümü veya sonraki hava durumu kullanılmaz.'),
 P('Toplam 40.466 geçerli örnek oluşmuştur. İlk 24 saat penceresi oluşturulamayan saatler, gözlenmemiş hedefler ve uzun boşluklu pencereler kaybedilen örneklerin nedenleridir. Testte yalnızca geçerli pencereler üzerinden kıyaslama yapılmıştır; bu yüzden sonuçlar tüm kayıtların kapsandığı anlamına gelmez.')]))
pages.append(('6. Üç klasik derin öğrenme modeli',[
 G('05_architectures','Şekil 5. CNN, LSTM, GRU ve hibrit ağların katman dizilimi.',220),
 H('CNN'),
 P('İki adet Conv1d katmanı zaman ekseninde 3 elemanlı çekirdek ve padding=1 kullanır. 15 giriş kanalından 64 kanala, ardından 64 kanaldan 64 kanala geçilir. ReLU sonrasında 24 × 64 aktivasyon düzleştirilir, 64 birimli tam bağlantılı katmana ve tek çıktıya aktarılır. Düzleştirme, penceredeki konum bilgisini korur; buna karşılık parametre sayısını artırır.'),
 H('LSTM'),
 P('LSTM, giriş, unutma ve çıktı kapılarıyla hücre durumunu günceller. 24 zaman adımı boyunca 64 boyutlu gizli durum hesaplanır. Son gizli durum dropout ve doğrusal çıkıştan geçirilerek bir tahmin üretilir. Hücre durumu, geleneksel RNN’lerde zor olan uzun bağımlılıkların taşınmasına yardımcı olur.'),
 H('GRU'),
 P('GRU, güncelleme ve sıfırlama kapıları ile önceki durumu ve yeni bilgiyi birleştirir. Ayrı bir hücre durumu kullanmadığından aynı gizli boyutta LSTM’den daha az parametre içerir. Son gizli durum dropout ve doğrusal katmana verilir. Bu mimari, hibrit ağdaki GRU bileşeniyle karşılaştırma için de temel oluşturur.'),
 T([['Model','Eğitilebilir parametre'],*[ [pretty(n),f"{M[n]['parameters']:,}".replace(',','.')] for n in names]])]))
pages.append(('6.1. Hibrit CNN–GRU–Attention mimarisi',[
 P('Hibrit model üç ardışık işlem uygular: 3 saatlik yerel örüntüleri öğrenen Conv1d, 24 adımın ardışık temsillerini üreten GRU ve tüm gizli durumlar üzerinde zamansal attention. CNN’in girdisi (batch, 15, 24), çıktısı (batch, 64, 24) biçimindedir. GRU’ya vermek için eksenler değiştirilir; GRU (batch, 24, 64) biçiminde gizli durum dizisi üretir.'),
 H('Attention’ın konumu ve hesabı'),
 P('Attention, GRU’nun ardından ve son doğrusal regresyon katmanından önce konumlanmaktadır. Her zaman adımının 64 boyutlu hᵢ vektörüne öğrenilebilir W dönüşümü, tanh ve skaler v projeksiyonu uygulanır. Böylece 24 skor elde edilir:'),
 P('eᵢ = vᵀ tanh(W hᵢ + b)'),
 P('αᵢ = exp(eᵢ) / Σⱼ exp(eⱼ)     ;     c = Σᵢ αᵢ hᵢ'),
 P('Softmax zaman boyutundadır; ağırlıkların toplamı her örnek için birdir. Ağırlıklı bağlam vektörü c, 64 boyutludur. Dropout (%20) ve tek birimli doğrusal katman son PM2.5 tahminini verir. Dikkat mekanizması geçmişin hangi temsilinin ağın tahmininde daha fazla ağırlık aldığını gösterir; tek başına nedensel açıklama değildir.'),
 T([['Katman','Çıkış şekli'],['Girdi','B × 24 × 15'],['Conv1d + ReLU','B × 64 × 24'],['Transpose + GRU','B × 24 × 64'],['Skor + softmax','B × 24'],['Ağırlıklı toplam','B × 64'],['Dropout + Linear','B × 1']]),
 G('10_attention','Şekil 6. Test pencerelerinde öğrenilen ortalama attention ağırlıkları.',185),
 P(f'Testte ortalama attention ağırlığı en yüksek olan gizli durum t{peak_hour} saatindedir (α = {fmt(peak_weight,4)}). Eşit ağırlık 1/24 ≈ 0,0417 olurdu. Bu, ağın ağırlık dağılımını betimler; tek saatlik girdinin bağımsız etkisini kanıtlamaz. Mimari bu proje için birleştirildi; bilimsel olarak ilk kez geliştirildiği iddia edilmemektedir.')]))
pages.append(('7. Eğitim ve erken durdurma',[
 T([['Parametre','Değer ve gerekçe'],['Gizli boyut','64; temsil kapasitesi ve CPU maliyeti arasında başlangıç tercihi'],['Conv1d çekirdek','3; yakın saatlerdeki yerel değişimler'],['Dropout','0,20; son temsilin tekil bileşenlere bağımlılığını azaltma'],['Optimizer','Adam, 0,001; uyarlamalı adım büyüklüğü'],['Batch','128; gradyan kararlılığı ve bellek verimliliği'],['Epoch / patience','50 / 7; doğrulama MSE’sinde 7 epoch iyileşme yoksa dur'],['Loss','MSE, standartlaştırılmış hedef; büyük hataları daha fazla cezalandırır'],['Tohum','42; tekrarlanabilirlik']]),
 P('Eğitim sırasındaki pencereler karıştırılır; bu pencerelerin içindeki saat sırası değişmez. Doğrulama ve test yükleyicileri kronolojik sıradadır. Her epoch sonrasında doğrulama kaybı hesaplanmış, en düşük değer görüldüğünde ağırlıklar saklanmıştır. Durdurma koşulu sağlandığında veya 50 epoch tamamlandığında en iyi ağırlıklar geri yüklenmiştir. Test verisi yalnızca seçilmiş ağırlıklarla değerlendirilmiştir.'),
 T([['Model','En iyi epoch','Toplam epoch','Val. MSE'],*[ [pretty(n),str(M[n]['best_epoch']),str(M[n]['epochs_run']),fmt(M[n]['best_val_loss'],4)] for n in names]]),
 G('06_loss_curves','Şekil 7. Eğitim ve doğrulama MSE eğrileri; kesikli çizgi seçilen epoch.',220),
 P(f'Seçilen epoch’larda doğrulama ve eğitim MSE farkları (doğrulama − eğitim): {gap_text}. Eğitim kaybı azalırken doğrulama kaybı iyileşmezse aşırı uyum riski vardır. Erken durdurma bu riski sınırlasa da en iyi kapasitenin veya overfitting bulunmadığının kanıtı değildir.')]))
pages.append(('7.1. Değerlendirme ölçütleri ve sonuçlar',[
 P('Metrikler 2014 yılına ait aynı 8.491 test penceresinde hesaplanmıştır. yᵢ gerçek, ŷᵢ model tahmini, ȳ test ortalaması ve n geçerli pencere sayısıdır. MAE ve RMSE’nin birimi µg/m³; MAPE yüzde, R² ise birimsizdir.'),
 P('MAE = Σ|yᵢ − ŷᵢ| / n     ;     RMSE = √[Σ(yᵢ − ŷᵢ)² / n]'),
 P('R² = 1 − Σ(yᵢ − ŷᵢ)² / Σ(yᵢ − ȳ)²'),
 P('MAPE = 100 × ortalama(|(yᵢ − ŷᵢ) / yᵢ|), yᵢ ≠ 0. Sıfır hedefler diğer ölçütlerde korunur. Test pencerelerinde sıfır hedef yoktur. Test loss, standartlaştırılmış hedefte ortalama kare hatadır. Negatif çıktılar orijinal ölçekte sıfıra kırpılmıştır; ham tahminler ve metrikler ayrıca saklanmıştır.'),
 T([['Model','R²','MAE','RMSE','MAPE (%)','Test MSE'],*[ [pretty(n),fmt(M[n]['R2'],4),fmt(M[n]['MAE']),fmt(M[n]['RMSE']),fmt(M[n]['MAPE']),fmt(M[n]['test_loss'],4)] for n in names]]),
 G('07_metric_comparison','Şekil 8. Test ölçütleri ve ağların parametre sayıları.',240),
 H('7.1.1. Persistence karşılaştırması ve fiziksel geçerlilik'),
 P('Eğitim gerektirmeyen Persistence yönteminde hedef t için t−1 saatindeki PM2.5 giriş değeri tahmin edilir. Dört ağla aynı 8.491 test zaman damgasında değerlendirilir; girişte en fazla üç saatlik eksik değerin ileri taşınmasına izin veren ortak veri hazırlama stratejisi aynen korunur.'),
 T([['Yöntem','RMSE (µg/m³)'],['Persistence',fmt(baseline['RMSE'])],*[ [pretty(n),fmt(M[n]['RMSE'])] for n in names]]),
 G('12_baseline_comparison','Şekil 8a. Persistence yöntemiyle dört ağın RMSE karşılaştırması.',190),
 P(f"LSTM'nin ham RMSE değeri {fmt(M['LSTM']['raw_RMSE'],4)} µg/m³ ve Persistence RMSE değeri {fmt(baseline['raw_RMSE'],4)} µg/m³'tür. Ham RMSE üzerinden (baseline − LSTM) / baseline × 100 = %{fmt(improvement,1)} iyileşme görülmüştür. İyileşme, kırpma öncesi ağ çıktıları ile hesaplandığından kırpma kaynaklı değişim ayrı tutulmuştur."),
 T([['Model','Negatif ham tahmin sayısı','En düşük ham tahmin (µg/m³)'],*[ [pretty(n),str(M[n]['prediction_negative_count']),fmt(M[n]['prediction_min_raw'])] for n in names]]),
 P('PM2.5 konsantrasyonu negatif olamayacağı için tahminler µg/m³ birimine geri çevrildikten sonra max(0, tahmin) ile sıfıra sınırlandırılmıştır. predicted_raw sütunu ham ağırlık çıktısını, predicted ise fiziksel olarak geçerli kırpılmış değeri saklar. Tablo ve karşılaştırma metrikleri kırpılmış değerlerle yeniden hesaplanmıştır; ham tahminlerin RMSE dahil ölçütleri JSON dosyalarında korunmuştur. Bu son işlem eğitim veya mimarileri değiştirmez ve tek başına olasılıksal kalibrasyon sağlamaz.'),
 P(f"RMSE’ye göre en iyi model {pretty(best)} ({fmt(M[best]['RMSE'])} µg/m³), MAE’ye göre {pretty(bestmae)} ({fmt(M[bestmae]['MAE'])} µg/m³), MAPE’ye göre {pretty(bestmape)} (%{fmt(M[bestmape]['MAPE'])}) olmuştur. {comparison}RMSE büyük hatalara daha duyarlıyken MAE tipik mutlak sapmayı, MAPE ise düşük gerçek değerlerdeki göreli hatayı vurgular. Ölçütler aynı sıralamayı vermek zorunda değildir.")]))
pages.append(('7.2. Tahminlerin görsel analizi',[
 G('08_forecasts','Şekil 9. Test döneminin ilk haftasında gerçek değerler ve saatlik tahminler.',250),
 P('Tahmin çizgileri gerçek değerlerin genel seviyesini ve kısa süreli değişimlerini takip etmektedir. Tek saatlik bir tahminde son ölçümün güçlü bilgi taşıması beklenir. Keskin değişimlerde hata büyüyebilir; model ani kirlilik değişimini ancak geçmiş verilerde gözlenebilen işaretler aracılığıyla öğrenebilir.'),
 G('09_scatter','Şekil 10. 2014 test döneminde gerçek ve tahmin nokta dağılımları.',260),
 P('45 derece çizgisi hatasız tahmini temsil eder. Noktaların çizgi çevresinde yoğunlaşması tahmin başarısına işaret eder; dağılımın genişliği özellikle yüksek kirlilik ölçümlerindeki belirsizliği göstermektedir. Nokta grafikleri sadece ortalama hata ölçütlerinin özetleyemediği dağılımı görünür kılar.')]))
pages.append(('8. Sonuç ve sınırlılıklar',[
 G('11_residuals','Şekil 11. Test kalıntılarının kutu grafiği.',165),
 P(f"Bir saat sonrası PM2.5 tahmininde {pretty(best)} modeli RMSE bakımından en düşük hataya ulaşmıştır. Hibrit model {fmt(h['MAE'])} µg/m³ MAE, {fmt(h['RMSE'])} µg/m³ RMSE ve {fmt(h['R2'],4)} R² ile test edilmiştir. {comparison}Ağların parametre sayıları farklı olduğundan bu sonuç yalnızca attention bileşeninin nedensel katkısı şeklinde yorumlanamaz. CNN+GRU attention’sız bir ablation, attention etkisini daha doğrudan ayırabilirdi."),
 P('Dört modelin de eğitim kaybı ile doğrulama kaybı birlikte incelenmiştir. CNN’de seçilen epoch sonrasında eğitim kaybı düşse bile doğrulama kaybının dalgalanması, daha fazla eğitimin genelleme hatasını artırabileceğine işaret etmiştir. En iyi doğrulama ağırlıklarının geri yüklenmesi bu riskin azaltılmasını sağlamıştır. Yeterli öğrenme ve genelleme hakkında kesin hüküm için farklı yıllar, birden çok rastgele tohum ve ayrı hiperparametre deneyleri gereklidir.'),
 P('Veri, tek bir tarihsel istasyon serisiyle sınırlıdır. Ölçülmeyen emisyonlar, trafik, farklı istasyonlar ve güncel koşullar kapsanmamıştır. Uzun ölçüm boşlukları dışlandığı için modelin bu saatlerdeki performansı bilinmemektedir. 2014 dışında bağımsız yeni bir test dönemi yoktur. Çalışma gerçek zamanlı hava kalitesi uyarı sistemi değildir.'),
 H('Sonraki adımlar'),
 P('24 saat ile 48 ve 72 saatlik pencereleri doğrulama döneminde sınamak, attention’sız CNN–GRU ile ablation yapmak ve negatif çıktı üretmeyen çıkış fonksiyonlarını karşılaştırmak yararlı olur. Farklı tohumlarla tekrarlı deneyler küçük hata farklarının kararlı olup olmadığını gösterebilir.')]))
pages.append(('Kod listesi ve kaynakça',[
 T([['Dosya / klasör','İşlev'],['common.py','Veri hazırlama, eğitim, Early Stopping, metrik'],['cnn.py / lstm.py / gru.py','Üç klasik model'],['hybrid_attention.py','CNN–GRU–Attention'],['run_all.py / visualize.py','Deney sırası ve grafikler'],['data/ / results/','Kaynak veri, eğitim geçmişleri, tahminler, metrikler'],['figures/ / models/','Grafikler ve en iyi ağırlıklar'],['report/','Rapor ve üretim kodu']]),
 H('Kaynakça'),
 P('[1] Chen, S. (2015). Beijing PM2.5 Data [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5JS49 (CC BY 4.0).'),
 P('[2] Huang, C.-J., & Kuo, P.-H. (2018). A Deep CNN-LSTM Model for Particulate Matter (PM2.5) Forecasting in Smart Cities. Sensors, 18(7), 2220. https://doi.org/10.3390/s18072220'),
 P('[3] Li, S., Xie, G., Ren, J., Guo, L., Yang, Y., & Xu, X. (2020). Urban PM2.5 Concentration Prediction via Attention-Based CNN–LSTM. Applied Sciences, 10(6), 1953. https://doi.org/10.3390/app10061953'),
 P('[4] Bekkar, A., Hssina, B., Douzi, S., & Douzi, K. (2021). Air-pollution prediction in smart city, deep learning approach. Journal of Big Data, 8, 161. https://doi.org/10.1186/s40537-021-00548-1'),
 P('[5] Cui, B., Liu, M., Li, S., Jin, Z., Zeng, Y., & Lin, X. (2023). Deep learning methods for atmospheric PM2.5 prediction: A comparative study of transformer and CNN-LSTM-attention. Atmospheric Pollution Research, 101833. https://doi.org/10.1016/j.apr.2023.101833'),
 P('[6] Zhang, Z., & Zhang, S. (2023). Modeling air quality PM2.5 forecasting using deep sparse attention-based transformer networks. International Journal of Environmental Science and Technology, 20, 13535–13550. https://doi.org/10.1007/s13762-023-04900-1'),
 P('Veri erişimi: https://archive.ics.uci.edu/dataset/381/beijing%2Bpm2%2B5%2Bdata'),
 P('Not: Bu projede AI desteği kullanılmıştır. Sonuçlar veri üzerinde çalıştırılan koddan üretilmiştir; literatür kaynakları DOI bağlantılarıyla verilmiştir.')]))

# PDF: Sayfa numarası ve rapor başlığı; tüm içerik Unicode fontlarıyla.
from matplotlib import get_data_path
fontdir=Path(get_data_path())/'fonts'/'ttf'
for n,file in [('DV','DejaVuSans.ttf'),('DVB','DejaVuSans-Bold.ttf')]:
    pdfmetrics.registerFont(TTFont(n,str(fontdir/file)))
blue=colors.HexColor('#183950'); ink=colors.HexColor('#1f2937'); grey=colors.HexColor('#607385')
styles={ 'p':ParagraphStyle('body',fontName='DV',fontSize=9.4,leading=13.8,textColor=ink,spaceAfter=7),
         'h':ParagraphStyle('sub',fontName='DVB',fontSize=11.6,leading=15,textColor=blue,spaceBefore=7,spaceAfter=5),
         'title':ParagraphStyle('title',fontName='DVB',fontSize=18,leading=22,textColor=blue,spaceAfter=13),
         'caption':ParagraphStyle('cap',fontName='DV',fontSize=8,leading=10.5,textColor=grey,spaceAfter=8),
         'cell':ParagraphStyle('cell',fontName='DV',fontSize=8.1,leading=10.5,textColor=ink),
         'header':ParagraphStyle('thead',fontName='DVB',fontSize=8.1,leading=10.5,textColor=colors.white)}
def para(s,k='p'):return Paragraph(escape(s),styles[k])
def footer(c,d):
    w,h=A4;c.setStrokeColor(colors.HexColor('#d2dce4'));c.line(43,42,w-43,42)
    c.setFont('DV',8);c.setFillColor(grey);c.drawString(43,27,'BEIJING PM2.5   |   DERİN ÖĞRENME FİNAL PROJESİ');c.drawRightString(w-43,27,str(d.page))
story=[]
for i,(head,items) in enumerate(pages):
    if i:story.append(PageBreak());story.append(para(head,'title'))
    else:story.append(Spacer(1,12))
    for item in items:
        k,*v=item
        if k=='p':story.append(para(v[0]))
        elif k=='h':story.append(para(v[0],'title' if i==0 and v[0]==title else 'h'))
        elif k=='g':
            f=graphs[v[0]]; w,hh=PILImage.open(f).size
            scale=min(500/w,v[2]/hh);story.append(Image(str(f),width=w*scale,height=hh*scale));story.append(para(v[1],'caption'))
        elif k=='t':
            rows=v[0]; c=len(rows[0]); widths=[500/c]*c
            if c==2:widths=[340,160] if rows[0]==['Bölüm','Sayfa'] else [155,345]
            if c==3:widths=[130,205,165]
            if c==4:widths=[105,125,125,145]
            cell=[[para(str(val),'header' if j==0 else 'cell') for val in row] for j,row in enumerate(rows)]
            table=Table(cell,colWidths=widths,repeatRows=1,hAlign='CENTER')
            table.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),blue),('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.white,colors.HexColor('#f0f5f8')]),('VALIGN',(0,0),(-1,-1),'TOP'),('BOTTOMPADDING',(0,0),(-1,-1),5),('TOPPADDING',(0,0),(-1,-1),5),('LINEBELOW',(0,-1),(-1,-1),.6,colors.HexColor('#d2dce4'))]))
            story.extend([table,Spacer(1,7)])
SimpleDocTemplate(str(OUT/'Beijing_PM25_Rapor.pdf'),pagesize=A4,leftMargin=43,rightMargin=43,topMargin=35,bottomMargin=49,title=title,author='Talha Berke Durğut').build(story,onFirstPage=footer,onLaterPages=footer)

# Word: aynı içerik, düzenlenebilir tablolar ve resimler.
doc=Document(); sec=doc.sections[0]; sec.page_width=Cm(21);sec.page_height=Cm(29.7)
sec.top_margin=Cm(1.45);sec.bottom_margin=Cm(1.7);sec.left_margin=Cm(1.55);sec.right_margin=Cm(1.55)
norm=doc.styles['Normal'];norm.font.name='Calibri';norm.font.size=Pt(10); norm.paragraph_format.space_after=Pt(5);norm.paragraph_format.line_spacing=1.07
for sn,sz in [('Heading 1',17),('Heading 2',12)]:
    s=doc.styles[sn];s.font.name='Calibri';s.font.size=Pt(sz);s.font.color.rgb=RGBColor.from_string('183950');s.paragraph_format.space_after=Pt(5);s.paragraph_format.space_before=Pt(5)
ft=sec.footer.paragraphs[0];ft.text='BEIJING PM2.5  |  DERİN ÖĞRENME FİNAL PROJESİ';ft.runs[0].font.size=Pt(8); ft.add_run('   •   ')
field=OxmlElement('w:fldSimple');field.set(qn('w:instr'),'PAGE');ft._p.append(field)
for i,(head,items) in enumerate(pages):
    if i:doc.add_page_break();doc.add_heading(head,level=1)
    for item in items:
        k,*v=item
        if k=='p':doc.add_paragraph(v[0])
        elif k=='h':doc.add_heading(v[0],level=1 if i==0 and v[0]==title else 2)
        elif k=='g':
            f=graphs[v[0]];w,hh=PILImage.open(f).size;scale=min(500/w,v[2]/hh)
            p=doc.add_paragraph();p.alignment=WD_ALIGN_PARAGRAPH.CENTER;p.add_run().add_picture(str(f),width=Pt(w*scale),height=Pt(hh*scale))
            p=doc.add_paragraph(v[1]);p.alignment=WD_ALIGN_PARAGRAPH.CENTER;p.runs[0].font.size=Pt(8)
        elif k=='t':
            rows=v[0];ta=doc.add_table(rows=0,cols=len(rows[0]));ta.style='Light Shading Accent 1'
            for j,row in enumerate(rows):
                cells=ta.add_row().cells
                for cell,val in zip(cells,row):
                    cell.text=str(val)
                    for pp in cell.paragraphs:
                        pp.paragraph_format.space_after=Pt(2)
                        for run in pp.runs:run.font.size=Pt(9);run.bold=j==0
doc.core_properties.title=title;doc.core_properties.author='Talha Berke Durğut'
doc.save(OUT/'Beijing_PM25_Rapor.docx')
print(f'{len(pages)} planned pages, PDF and DOCX saved')
