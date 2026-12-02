# 🧠 Beyin MR'ında Tümör Bölgesi İyileştirme

**Klasik görüntü işleme ile yapay zekânın (U-Net) karşılaştırması**
*Tumor region enhancement in brain MRI: classical image processing vs. a U-Net trained from scratch.*

İSTÜN · Görüntü İşleme dersi projesi · Aralık 2026

> ⚠️ **Tıbbi uyarı:** Bu proje yalnızca eğitim ve araştırma amaçlıdır. Tıbbi teşhis, tedavi veya klinik karar için kullanılamaz.

![Segmentasyon: klasik vs yapay zekâ](images/arayuz_2_segmentasyon.png)

## Ne yapıyor?

Beyin MR görüntülerinde tümörlü bölgeyi daha görünür hâle getiren ve sınırlarını çıkaran bir işlem hattı kurduk. Her adımda birden fazla yöntemi **aynı test görüntülerinde** karşılaştırdık:

| Modül | Konu | Denenen yöntemler | Ölçüt |
|---|---|---|---|
| 1 | Gürültü azaltma | Gauss, medyan, bilateral, non-local means (NLM) | PSNR, SSIM, tümör sınırı SSIM'i |
| 2 | Kontrast iyileştirme | Histogram eşitleme, CLAHE, kontrast germe, gamma | Entropi, gradyan, tümör kontrastı C |
| 3 | Sınır çıkarma (segmentasyon) | Otsu / Multi-Otsu / uyarlamalı eşik + morfoloji, bölge büyütme (sabit ve uyarlamalı tolerans) | Dice, IoU |
| 4 | Arayüz ve karşılaştırma | Gradio arayüzü + sıfırdan eğitilmiş **U-Net** | Dice, Wilcoxon testi |

## Sonuçlar

30 test görüntüsünde (her tümör türünden 10, eğitimde kullanılmayan hastalardan):

![Sonuç grafiği](images/sonuclar_grafik.png)

| Yöntem | Kullanıcı yardımı | Ortalama Dice | Glioma | Hipofiz | Meningioma |
|---|---|---|---|---|---|
| **Yapay zekâ (U-Net)** | Yok | **0,757** | 0,605 | 0,870 | 0,796 |
| Uyarlamalı bölge büyütme | Tümöre tıklama | 0,599 | 0,496 | 0,606 | 0,696 |
| Sabit toleranslı bölge büyütme | Tümöre tıklama | 0,558 | 0,267 | 0,675 | 0,731 |
| Otomatik (Otsu + morfoloji) | Yok | 0,208 | 0,076 | 0,177 | 0,371 |

- U-Net, tıklama yardımı alan klasik yöntemi **30 görüntünün 23'ünde** geçti (Wilcoxon işaretli sıralar testi, **p = 0,009**).
- **Gürültü:** Tümör kenarını en iyi Gauss filtresi korudu; genel SSIM'de medyan filtre öndeydi.
- **Kontrast:** Kontrast germe tümör kontrastını 30 görüntünün 30'unda artırdı; global histogram eşitleme 25'inde düşürdü.
- **Ön işleme** (Gauss + gamma) segmentasyonu anlamlı biçimde iyileştirmedi.

### Başarılı ve başarısız örnekler

![Galeri](images/galeri.png)

🔴 uzman sınırı · 🟢 klasik bölge büyütme · 🟡 U-Net

En zor tür **glioma**: sınırı belirsiz ve içi düzensiz olduğu için hem bölge büyütme hem U-Net zorlanıyor. Bölge büyütme, tümörle benzer parlaklıktaki komşu dokuya "taşabiliyor"; U-Net ise bazen tümör dışında küçük sahte lekeler üretiyor (arayüzdeki "sadece en büyük bölgeyi tut" seçeneği bunun için).

## Arayüz

| Gürültü ve kontrast | Sonuçlar |
|---|---|
| ![](images/arayuz_1_gurultu_kontrast.png) | ![](images/arayuz_3_sonuclar.png) |

- **1 · Gürültü ve Kontrast:** Yapay gürültü ekle, filtre ve kontrast yöntemini seç; PSNR, SSIM ve tümör kontrastı anında hesaplanır.
- **2 · Segmentasyon:** Tümörün üstüne tıkla; klasik yöntem o noktadan büyür, U-Net hiçbir yardım almadan tahmin eder. İkisi uzman maskesiyle karşılaştırılır.
- **3 · Sonuçlar:** Özet tablo.

## Kurulum ve çalıştırma

Python 3.10 veya üstü gerekir.

```bash
git clone https://github.com/albayrakakin456-lang/tumor-enhancement.git
cd tumor-enhancement

python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS / Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

**Arayüzü açmak için:**

```bash
python app.py
```

Tarayıcıda `http://127.0.0.1:7860` adresini aç. Ekran kartı gerekmez; model CPU'da çalışır.

**Notebook'u çalıştırmak için:** `tumor_enhancement.ipynb` dosyasını Jupyter veya Google Colab'da aç ve hücreleri sırayla çalıştır. Veri seti ilk çalıştırmada Hugging Face'ten otomatik indirilir. Modeli yeniden eğitmek için ekran kartı (CUDA) önerilir; eğitilmiş ağırlıklar zaten `tumor_unet.pt` dosyasında.

**README görsellerini yeniden üretmek için:** `python gorsel_uret.py` (Chrome veya Edge gerekir).

## Dosyalar

| Dosya | Ne işe yarar |
|---|---|
| `tumor_enhancement.ipynb` | Tüm deneyler: veri, 4 modül, U-Net eğitimi, istatistiksel testler |
| `app.py` | Gradio arayüzü (notebook'tan bağımsız çalışır) |
| `tumor_unet.pt` | Eğitilmiş U-Net ağırlıkları (7,8 MB) |
| `ornekler.npz` | Arayüzdeki 30 test görüntüsü ve uzman maskeleri |
| `gorsel_uret.py` | README'deki görselleri üretir |
| `requirements.txt` | Gerekli Python paketleri |

## Veri

**Jun Cheng, *brain tumor dataset*, Figshare, 2017.** DOI: [10.6084/m9.figshare.1512427](https://doi.org/10.6084/m9.figshare.1512427) · Lisans: **CC BY 4.0**

- 233 hastadan 3.064 adet T1 ağırlıklı, kontrastlı beyin MR kesiti (512×512)
- 3 tümör türü: meningioma (708), glioma (1.426), hipofiz (930)
- Her kesitte uzmanın çizdiği tümör maskesi (doğru cevap)
- Notebook veriyi Hugging Face'teki [`chehablab/JCBTD`](https://huggingface.co/datasets/chehablab/JCBTD) kopyasından indirir.
- `ornekler.npz`, bu veri setinden alınmış 30 kesittir ve aynı lisansla paylaşılır.

## Yapay zekâ modeli

- **Mimari:** U-Net (kodlayıcı–kod çözücü, atlama bağlantıları), 1,9 milyon parametre, sıfırdan yazıldı ve eğitildi (hazır model değil).
- **Giriş:** 256×256 gri görüntü → her piksel için "tümör mü?" olasılığı.
- **Kayıp:** BCE + Dice · **Optimizasyon:** Adam (lr 1e-3), ReduceLROnPlateau.
- **Veri bölme hasta bazında:** Test hastalarının hiçbir kesiti eğitimde yok. 2.024 eğitim, 232 doğrulama kesiti.
- 50 epok eğitildi; doğrulama Dice'ı en yüksek olan 33. epok (0,715) seçildi. Rastgelelik tohumu sabit (42).

## Sınırlılıklar

- Klasik bölge büyütmenin başlangıç noktası, uzman maskesinin merkezinden alındı (kullanıcının tümöre doğru tıkladığı varsayılıyor). Bu yüzden klasik yöntemin sonuçları gerçek kullanımdan biraz **iyimser**.
- Test kümesi küçük (30 görüntü). Sonuçlar türler arasında belirgin farklılık gösteriyor.
- Ayar (parametre seçimi) için kullanılan görüntülerin 4 hastası, test hastalarıyla ortak.
- Derin öğrenme sonuçları rastgeleliğe duyarlı: aynı kodla yapılan farklı eğitimlerde test Dice'ı 0,69–0,82 arasında değişti.
- Model tek bir veri setinde ve tek bir MR türünde (T1 kontrastlı) eğitildi; başka hastane veya cihaz görüntülerinde başarısı bilinmiyor.
