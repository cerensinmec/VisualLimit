
# VisualLimit

### Sınırlı Görsel Bilgi Altında İnsan ve Yapay Zekâ Algısının Psikometrik Analizi ve Adaptif Spektral Optimizasyon

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?logo=opencv&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![Gradio](https://img.shields.io/badge/Gradio-FF7C00)
![Computer Vision](https://img.shields.io/badge/Computer%20Vision-Research-black)

## Proje Hakkında

VisualLimit, sınırlı ve bozulmuş görsel bilgi altında insan ve yapay zekânın nesne tanıma davranışlarını karşılaştıran, derin öğrenme modellerinin görsel dayanıklılığını inceleyen ve sınıflandırma performansını iyileştirmeye yönelik hibrit optimizasyon yaklaşımı sunan bir bilgisayarlı görme araştırma projesidir.

Proje kapsamında insan algısı, görüntülerin piksel, uzamsal ve spektral özellikleri ile farklı derin öğrenme mimarilerinin sınıflandırma davranışları birlikte değerlendirilmiştir.

Geliştirilen yaklaşım, ön eğitimli modellerin ağırlıklarını değiştirmeden görüntüye özgü adaptif spektral filtreleme ve kategori düzeyinde karar optimizasyonu gerçekleştirir.

## Öne Çıkan Bulgular

| Gösterge | Sonuç |
|---|---:|
| İncelenen görüntü | 7.360 |
| Analiz edilen insan yanıtı | 29.440 |
| Nesne kategorisi | 16 |
| Görsel bozulma türü | 6 |
| Deney koşulu | 41 |
| Derin öğrenme mimarisi | 5 |
| Birleştirilmiş doğruluk artışı | +2,01 yüzde puan |
| Düzeltilen hatalı tahmin | 198 |
| Bootstrap tekrar sayısı | 2.000 |

## Problem Tanımı

İnsanlar, görsel bilginin eksik veya bozulmuş olduğu durumlarda nesneleri tanımaya devam edebilmektedir. Ancak yapay zekâ modellerinin aynı koşullardaki davranışları insan algısından farklılaşabilmektedir.

Geleneksel sınıflandırma başarısı, modellerin görsel bozulmalara karşı ne kadar dayanıklı olduğunu tek başına açıklamak için yeterli değildir.

VisualLimit, bu farklılıkları inceleyerek modellerin hangi görsel bilgilerden yararlandığını, hangi koşullarda başarısız olduğunu ve mevcut model ağırlıkları değiştirilmeden performanslarının nasıl iyileştirilebileceğini araştırmaktadır.

## Araştırma Soruları

- İnsanlar ve yapay zekâ modelleri sınırlı görsel bilgi altında nasıl farklılaşmaktadır?
- Görsel bozulmanın türü ve şiddeti nesne tanıma performansını nasıl etkilemektedir?
- Piksel, uzamsal ve spektral özellikler sınıflandırma başarısıyla nasıl ilişkilidir?
- Farklı model mimarileri hangi frekans bileşenlerine daha duyarlıdır?
- Görüntüye özgü adaptif filtreleme sınıflandırma performansını artırabilir mi?
- Spektral filtreleme ve kategori optimizasyonunun birleştirilmesi görsel dayanıklılığı iyileştirebilir mi?

## Veri Seti

Araştırmada Bethge Lab tarafından geliştirilen Model-vs-Human veri seti kullanılmıştır.

Veri seti, farklı görsel bozulma koşulları altında elde edilen insan yanıtlarını ve ilgili nesne görüntülerini içermektedir.

| Özellik | Değer |
|---|---:|
| Toplam görüntü | 7.360 |
| İnsan yanıtı | 29.440 |
| Nesne kategorisi | 16 |
| Bozulma türü | 6 |
| Deney koşulu | 41 |
| Model girdi boyutu | 224 × 224 × 3 |

### Veri Bölümlendirme

| Veri kümesi | Görüntü | İnsan yanıtı |
|---|---:|---:|
| Eğitim | 5.160 | 20.640 |
| Doğrulama | 1.104 | 4.416 |
| Test | 1.096 | 4.384 |
| Toplam | 7.360 | 29.440 |

Veri sızıntısını azaltmak amacıyla bölümlendirme kaynak görüntü kimlikleri üzerinden gerçekleştirilmiştir. Aynı kaynak görüntüden türetilen örneklerin farklı veri kümelerine dağılması engellenmiştir.

Görsel bozulma koşullarının ve insan yanıtlarıyla yapılan karşılaştırmaların tutarlılığını korumak amacıyla geleneksel veri artırma yöntemleri uygulanmamıştır.

Veri kaynağı: [Model-vs-Human](https://github.com/bethgelab/model-vs-human)

## Kullanılan Modeller

Araştırmada ImageNet-1K üzerinde önceden eğitilmiş beş farklı derin öğrenme mimarisi değerlendirilmiştir.

| Model | Mimari |
|---|---|
| ResNet50 | Residual CNN |
| EfficientNet-B0 | Verimli CNN |
| ConvNeXt-Tiny | Modern CNN |
| ViT-B/16 | Vision Transformer |
| Swin-T | Hierarchical Vision Transformer |

CNN ve Transformer tabanlı mimariler birlikte değerlendirilerek farklı görsel temsil mekanizmalarının bozulmuş görüntüler üzerindeki davranışları incelenmiştir.

Derin öğrenme modellerinin ön eğitimli ağırlıkları sabit tutulmuştur. Eğitim ve optimizasyon işlemleri, geliştirilen filtre seçimi ve kategori karar mekanizmaları üzerinde gerçekleştirilmiştir.

## Araştırma Metodolojisi

### 1. Veri Hazırlama ve Doğrulama

- Veri setinin yapısal analizi
- İnsan yanıtlarının birleştirilmesi
- Görüntü ve deney kayıtlarının eşleştirilmesi
- Veri kalitesi kontrolleri
- Kaynak görüntü temelli veri bölümlendirme

### 2. İnsan Görsel Algısı Analizi

- Nesne tanıma doğruluğu
- Bozulma koşullarına göre performans
- Kategori bazlı başarı
- Tepki süresi analizi
- Hız ve doğruluk ilişkisi
- Katılımcı performansı
- Karışıklık matrisleri
- Görüntü zorluk seviyeleri

### 3. Görsel Özellik Çıkarımı

Görüntüler üç farklı temsil düzeyinde incelenmiştir.

| Özellik grubu | İnceleme alanı |
|---|---|
| Piksel | Görüntünün temel yoğunluk ve dağılım özellikleri |
| Uzamsal | Görüntünün yapısal ve mekânsal özellikleri |
| Spektral | Frekans bileşenleri ve enerji dağılımları |

### 4. İnsan ve Yapay Zekâ Karşılaştırması

İnsanların ve derin öğrenme modellerinin nesne tanıma davranışları farklı görsel bozulma koşulları altında karşılaştırılmıştır.

Model performansı, kategori bazlı hatalar, görsel dayanıklılık ve psikometrik eğriler üzerinden değerlendirilmiştir.

### 5. Frekans Bandı Ablasyonu

Farklı frekans bileşenlerinin model performansına katkısı araştırılmıştır.

Bu aşamada frekans bantlarına yapılan müdahalelerin sınıflandırma davranışları üzerindeki etkileri incelenerek adaptif spektral optimizasyon yaklaşımının temeli oluşturulmuştur.

## Önerilen Hibrit Optimizasyon Yaklaşımı

VisualLimit'in temel araştırma katkısı, görüntü düzeyinde spektral optimizasyon ile model çıktısı düzeyinde kategori optimizasyonunun birleştirilmesidir.

### Adaptif Spektral Optimizasyon

Her görüntü için aynı filtrenin kullanılması yerine görüntünün özelliklerine göre uygun filtre seçilmektedir.

- 9 görsel özellik
- 7 aday spektral filtre
- 3 Random Forest seçicisi
- 200 ağaç
- Maksimum ağaç derinliği: 6
- 520 eğitim görüntüsü
- FFT ve IFFT tabanlı frekans müdahalesi

Bu mekanizma, görüntülerin frekans bileşenlerini model çıkarımı öncesinde düzenlemektedir.

### Kategori Optimizasyonu

Modelin ürettiği sınıflandırma skorları kategori düzeyinde optimize edilmektedir.

- L-BFGS-B optimizasyon algoritması
- 33 optimizasyon parametresi
- 8 farklı yapılandırma
- Maksimum 200 iterasyon
- Doğrulama Macro F1 temelli yapılandırma seçimi

### Hibrit Sistem Akışı

```mermaid
flowchart TD
    A[Girdi Görüntüsü] --> B[Görsel Özellik Çıkarımı]
    B --> C[Random Forest Filtre Seçimi]
    C --> D[FFT ve Spektral Optimizasyon]
    D --> E[IFFT ve Görüntü Oluşturma]
    E --> F[Ön Eğitimli Derin Öğrenme Modeli]
    F --> G[Kategori Eşleme]
    G --> H[Kategori Optimizasyonu]
    H --> I[Nihai Nesne Tahmini]
```

## Karşılaştırılan Yöntemler

| Yöntem | Spektral filtreleme | Kategori optimizasyonu |
|---|---|---|
| Baseline | Yok | Yok |
| Kategori optimizasyonu | Yok | Var |
| Sabit spektral filtreleme | Sabit filtre | Yok |
| Adaptif spektral filtreleme | Görüntüye özgü | Yok |
| Hibrit optimizasyon | Görüntüye özgü | Var |

Bu deneysel tasarım sayesinde önerilen yöntemin bileşenleri ayrı ayrı değerlendirilmiş ve birlikte kullanımlarının etkisi araştırılmıştır.

## Deneysel Sonuçlar

Nihai değerlendirme 1.096 test görüntüsü, beş model mimarisi ve üç farklı rastgele tohum kullanılarak gerçekleştirilmiştir.

### Model Performans Karşılaştırması

Aşağıdaki değerler sınıflandırma doğruluğunu (%) göstermektedir.

| Model | Baseline | Kategori | Sabit | Adaptif | Hibrit |
|---|---:|---:|---:|---:|---:|
| ResNet50 | 63,14 | 64,78 | 64,23 | 63,29 | 64,57 |
| EfficientNet-B0 | 51,73 | 53,47 | 53,38 | 53,44 | 55,29 |
| ConvNeXt-Tiny | 69,25 | 70,16 | 69,62 | 69,65 | 70,13 |
| ViT-B/16 | 61,13 | 63,69 | 62,50 | 62,38 | 63,66 |
| Swin-T | 67,70 | 68,43 | 68,98 | 68,55 | 69,28 |

### Hibrit Optimizasyon Kazanımları

| Model | Baseline | Hibrit | Değişim |
|---|---:|---:|---:|
| ResNet50 | %63,14 | %64,57 | +1,43 puan |
| EfficientNet-B0 | %51,73 | %55,29 | +3,56 puan |
| ConvNeXt-Tiny | %69,25 | %70,13 | +0,88 puan |
| ViT-B/16 | %61,13 | %63,66 | +2,53 puan |
| Swin-T | %67,70 | %69,28 | +1,58 puan |

### Temel Bulgular

- Beş modelin tamamında temel çizgiye göre doğruluk artışı gözlenmiştir.
- En yüksek doğruluk kazanımı EfficientNet-B0 modelinde elde edilmiştir.
- Birleştirilmiş sistem doğruluğunda 2,01 yüzde puanlık artış sağlanmıştır.
- 5.480 model kararında 198 hatalı tahmin düzeltilmiş, 88 yeni hata oluşmuştur.
- İncelenen iki hedef hata türünde %48,49 ve %41,71 oranında azalma gözlenmiştir.
- Görsel dayanıklılık eğrilerinin altında kalan alanda (AUC) 0,0266 artış elde edilmiştir.

## İstatistiksel Güvenilirlik

Deneysel sonuçların rastgeleliğe duyarlılığını ve güvenilirliğini incelemek amacıyla ek değerlendirmeler gerçekleştirilmiştir.

| Değerlendirme | Yapılandırma |
|---|---|
| Rastgele tohumlar | 42, 123, 2026 |
| Bootstrap | 2.000 eşleştirilmiş tekrar |
| Güven düzeyi | %95 |
| Birleştirilmiş doğruluk artışı | +2,01 yüzde puan |
| Doğruluk artışı güven aralığı | +1,29 – +2,71 |
| AUC artışı | +0,0266 |
| AUC artışı güven aralığı | +0,0176 – +0,0354 |

Ek olarak öğrenme eğrileri, psikometrik analizler, kategori eşleme duyarlılığı ve görsel başarısızlık örnekleri incelenmiştir.

## Değerlendirme Metrikleri

- Accuracy
- Macro Precision
- Macro Recall
- Macro F1
- Confusion Matrix
- Psychometric AUC
- Bootstrap Confidence Interval
- Category-level Error Analysis

## Projenin Özgün Katkıları

- İnsan ve yapay zekâ algısının çok boyutlu karşılaştırılması.
- Piksel, uzamsal ve spektral görüntü özelliklerinin birlikte değerlendirilmesi.
- Görüntüye özgü Random Forest tabanlı adaptif filtre seçimi.
- Model ağırlıkları değiştirilmeden performans optimizasyonu.
- Spektral ve kategorik optimizasyonun hibrit bir sistemde birleştirilmesi.
- Ablasyon deneyleriyle yöntem bileşenlerinin ayrı ayrı değerlendirilmesi.
- Psikometrik eğriler ve istatistiksel güven aralıklarıyla görsel dayanıklılık analizi.
- Araştırma bulgularının etkileşimli bir uygulamaya dönüştürülmesi.

## Etkileşimli Demo

Araştırmanın uygulamalı olarak deneyimlenebilmesi için Gradio tabanlı bir arayüz geliştirilmiştir.

Demo üzerinden kullanıcılar:

- Görsel bozulma türünü değiştirebilir.
- Bozulma şiddetini belirleyebilir.
- Kendi nesne tahminlerini yapabilir.
- Beş farklı yapay zekâ modelinin tahminlerini inceleyebilir.
- Optimizasyon öncesi ve sonrası görüntüleri karşılaştırabilir.
- Seçilen spektral filtreyi görüntüleyebilir.
- Temel çizgi ve hibrit optimizasyon sonuçlarını karşılaştırabilir.

Demo kaynak kodları: [demo/](demo/)

## Sonuçlar ve Görselleştirmeler

Araştırma kapsamında oluşturulan grafikler ve deney çıktıları ilgili klasörlerde sunulmaktadır.

| Analiz | Sonuçlar |
|---|---|
| İnsan performansı | [İncele](results/31_human_performance/) |
| Görsel bozulma analizi | [İncele](results/32_distortion_conditions/) |
| Karışıklık matrisleri | [İncele](results/37_confusion_matrix/) |
| Piksel analizi | [İncele](results/44_pixel_visualization/) |
| Uzamsal analiz | [İncele](results/47_spatial_visualization/) |
| Spektral analiz | [İncele](results/51_spectral_visualization/) |
| İnsan ve AI karşılaştırması | [İncele](results/53_human_ai_comparison/) |
| Frekans ablasyonu | [İncele](results/61_frequency_ablation/) |
| Adaptif spektral optimizasyon | [İncele](results/62_adaptive_spectral_optimization/) |
| Hibrit optimizasyon | [İncele](results/63_hybrid_evaluation/) |
| Psikometrik analiz | [İncele](results/64_psychometric_analysis/) |
| Bootstrap analizi | [İncele](results/65_bootstrap_analysis/) |
| Öğrenme eğrileri | [İncele](results/67_learning_curves/) |
| Görsel başarısızlık analizi | [İncele](results/68_visual_failure_analysis/) |

## Kullanılan Teknolojiler

| Alan | Teknolojiler |
|---|---|
| Programlama | Python |
| Derin öğrenme | PyTorch, Torchvision |
| Makine öğrenmesi | Scikit-learn, Random Forest |
| Görüntü işleme | OpenCV, Pillow |
| Veri analizi | NumPy, Pandas |
| Optimizasyon | SciPy, L-BFGS-B |
| Frekans analizi | FFT, IFFT |
| Görselleştirme | Matplotlib |
| Kullanıcı arayüzü | Gradio |
| Araştırma ortamı | Google Colab, Jupyter Notebook |
| Donanım | NVIDIA Tesla T4 GPU |

## Proje Yapısı

```text
VisualLimit/
├── src/
│   ├── setup/
│   ├── data/
│   ├── human_analysis/
│   └── features/
├── experiments/
├── demo/
├── results/
├── notebooks/
│   └── VisualLimit_review.ipynb
├── stage_manifest.json
├── run_pipeline.py
├── requirements.txt
├── .gitignore
└── README.md
```

| Dosya / Klasör | Açıklama |
|---|---|
| src/ | Veri hazırlama, analiz ve özellik çıkarımı |
| experiments/ | Model deneyleri ve optimizasyon çalışmaları |
| demo/ | Etkileşimli uygulama |
| results/ | Deney sonuçları ve görselleştirmeler |
| notebooks/ | Araştırma notebook dosyası |
| stage_manifest.json | Araştırma aşamalarının yapılandırması |
| run_pipeline.py | Deney aşamalarının yürütülmesine yönelik giriş dosyası |
| requirements.txt | Proje bağımlılıkları |

## Kurulum ve İnceleme

Depoyu yerel bilgisayarınıza indirmek için:

```bash
git clone https://github.com/cerensinmec/VisualLimit.git
cd VisualLimit
```

Gerekli Python bağımlılıklarını kurmak için:

```bash
pip install -r requirements.txt
```

Araştırma sürecini incelemek için:

[VisualLimit Research Notebook](notebooks/VisualLimit_review.ipynb)

Orijinal deneyler Google Colab ve GPU destekli bir çalışma ortamında gerçekleştirilmiştir. Deneylerin yeniden yürütülmesi için harici veri setinin, model ağırlıklarının ve çalışma ortamına özgü dosya yollarının hazırlanması gerekebilir.

Modüler depo yapısının temiz bir çalışma ortamında uçtan uca yeniden üretilebilirliği henüz doğrulanmamıştır.

## Sınırlılıklar

- Hibrit optimizasyon her model ve her değerlendirme metriğinde üstünlük sağlamamıştır.
- ConvNeXt ve ViT modellerinde Macro F1 düşüşü gözlenmiştir.
- ConvNeXt doğruluk kazanımının güven aralığı sıfırı içermektedir.
- Kategori optimizasyonunda hedeflenen katı sınıf koruma ölçütlerinin tamamı sağlanamamıştır.
- Araştırmanın önceki keşifsel aşamalarında veri setinin tamamı incelendiğinden test kümesi tamamen bağımsız bir dış doğrulama veri seti değildir.
- Bulguların farklı veri setleri ve gerçek dünya koşullarında ayrıca doğrulanması gerekmektedir.
- Etkileşimli demoda oluşturulan bozulmalar, orijinal psikofiziksel deney protokolünün birebir tekrarı değildir.

## Gelecek Çalışmalar

- Farklı veri setlerinde bağımsız doğrulama.
- Yeni CNN ve Transformer mimarilerinin değerlendirilmesi.
- Daha gelişmiş adaptif filtre seçim mekanizmaları.
- Kategori bazlı performans kayıplarının azaltılması.
- Gerçek zamanlı görüntü işleme sistemlerine entegrasyon.
- Görsel dayanıklılık odaklı model değerlendirme araçlarının geliştirilmesi.

## Potansiyel Uygulama Alanları

VisualLimit kapsamında araştırılan yöntemler, ek doğrulama ve geliştirme çalışmalarıyla aşağıdaki alanlarda değerlendirilebilir:

- Görsel kalite değerlendirme sistemleri
- Düşük kaliteli görüntülerde nesne tanıma
- Otonom sistemlerde görsel dayanıklılık
- Endüstriyel görüntü işleme
- Yapay zekâ model güvenilirliği
- İnsan ve yapay zekâ algısı araştırmaları

## Veri Kaynağı ve Referanslar

- [Model-vs-Human — Bethge Lab](https://github.com/bethgelab/model-vs-human)
- [PyTorch](https://pytorch.org/)
- [Scikit-learn](https://scikit-learn.org/)
- [OpenCV](https://opencv.org/)
- [Gradio](https://www.gradio.app/)

Harici veri setleri ve ön eğitimli model ağırlıkları kendi lisans ve kullanım koşullarına tabidir.

## Akademik Bilgi

**Üniversite:** İstanbul Medeniyet Üniversitesi

**Bölüm:** Bilgisayar Mühendisliği

**Ders:** BİL458 — Bilgisayarlı Görme

**Dönem:** 2026–2027 Güz Dönemi

---

VisualLimit — Exploring the boundaries of human and artificial visual perception.
