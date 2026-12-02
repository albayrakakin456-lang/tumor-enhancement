# =============================================================================
# Beyin MR'ında Tümör Bölgesi İyileştirme: Klasik Görüntü İşleme vs Yapay Zekâ
# Gradio arayüzü: python app.py ile çalıştırılır.
#
# Bu dosya, notebook'taki fonksiyonların sadece uygulamanın ihtiyaç duyduğu
# kısmını içerir. Model eğitimi burada YOK; eğitilmiş ağırlıklar
# (tumor_unet.pt) dosyadan yüklenir ve tahmin CPU'da yapılır.
#
# Gereken dosyalar (bu dosyayla aynı klasörde):
#   - tumor_unet.pt  : eğittiğimiz U-Net'in ağırlıkları
#   - ornekler.npz   : 30 test görüntüsü + uzman maskeleri + etiketler
# =============================================================================

import time

import cv2
import gradio as gr
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from matplotlib.figure import Figure
from scipy import ndimage as ndi
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

# PyTorch en fazla 2 işlemci çekirdeği kullansın; geri kalanı Windows'a ve ekrana kalsın (donmayı önler)
torch.set_num_threads(2)

# -----------------------------------------------------------------------------
# Sabitler
# -----------------------------------------------------------------------------
BOYUT = 512            # görüntülerin işlendiği boyut
YZ_BOYUT = 256         # U-Net'in eğitildiği boyut
PIKSEL_MM = 0.49       # veri seti açıklamasına göre bir piksel ≈ 0,49 mm
EN_IYI_K = 2.5         # Adım 8'de seçilen uyarlamalı tolerans katsayısı
ETIKET_ADLARI = {1: "Meningioma", 2: "Glioma", 3: "Hipofiz"}
KIRMIZI, YESIL, SARI = (255, 60, 60), (60, 255, 60), (255, 220, 0)

# -----------------------------------------------------------------------------
# Örnek görüntüler
# -----------------------------------------------------------------------------
_veri = np.load("ornekler.npz")
ORNEK_GORUNTULER = _veri["images"]                # (30, 512, 512) uint8
ORNEK_MASKELER = _veri["masks"].astype(bool)      # (30, 512, 512) bool
ORNEK_ETIKETLER = _veri["labels"]                 # (30,)
ORNEK_INDISLER = _veri["indices"]                 # (30,) veri setindeki sıra numaraları


# =============================================================================
# 1) KLASİK YÖNTEMLER (Modül 1, 2, 3)
# =============================================================================
def gurultu_ekle(img, sigma, seed=0):
    """Ortalaması 0, standart sapması sigma olan Gauss gürültüsü ekler."""
    rng = np.random.default_rng(seed)
    sonuc = img.astype(np.float64) + rng.normal(0, sigma, img.shape)
    return np.clip(sonuc, 0, 255).astype(np.uint8)


def filtre_uygula(ad, g, guc):
    """Tek bir 'güç' değerini (1-5) her filtrenin kendi ayarına çevirir."""
    if ad == "Gauss":
        k = 2 * guc + 1
        return cv2.GaussianBlur(g, (k, k), 0)
    if ad == "Medyan":
        return cv2.medianBlur(g, 2 * guc + 1)
    if ad == "Bilateral":
        return cv2.bilateralFilter(g, 9, 25 * guc, 50)
    if ad == "NLM":
        return cv2.fastNlMeansDenoising(g, None, h=5 + 5 * guc,
                                        templateWindowSize=7, searchWindowSize=21)
    return g


def bas_maskesi(g, esik=10):
    """Kafanın kapladığı alan (siyah arka plan hariç)."""
    return g > esik


def kontrast_germe(g, alt=5, ust=95):
    lo, hi = np.percentile(g[bas_maskesi(g)], [alt, ust])
    s = (g.astype(np.float64) - lo) / max(hi - lo, 1e-6) * 255
    return np.clip(s, 0, 255).astype(np.uint8)


def gamma_duzeltme(g, gm):
    tablo = ((np.arange(256) / 255.0) ** gm * 255).astype(np.uint8)
    return cv2.LUT(g, tablo)


def kontrast_uygula(ad, g):
    """Modül 2'de seçtiğimiz ayarlarla kontrast yöntemi."""
    if ad == "HE":
        return cv2.equalizeHist(g)
    if ad == "CLAHE":
        return cv2.createCLAHE(clipLimit=4.0, tileGridSize=(8, 8)).apply(g)
    if ad == "Germe":
        return kontrast_germe(g, 5, 95)
    if ad == "Gamma":
        return gamma_duzeltme(g, 1.5)
    return g


def tumor_kontrasti(g, mask, bas, genislik=31):
    """C = |μ_tümör − μ_çevre| / (μ_tümör + μ_çevre)."""
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (genislik, genislik))
    halka = cv2.dilate(mask.astype(np.uint8), k).astype(bool) & ~mask & bas
    if not mask.any() or not halka.any():
        return float("nan")
    mt = g[mask].astype(np.float64).mean()
    mr = g[halka].astype(np.float64).mean()
    return abs(mt - mr) / (mt + mr) if (mt + mr) > 0 else float("nan")


def elips(boyut):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (boyut, boyut))


def beyin_maskesi(g, asinma=45):
    """Kafanın içini bulur, kenardan aşındırarak kafatasını atar."""
    bas = (g > 10).astype(np.uint8)
    n, etiketler, stats, _ = cv2.connectedComponentsWithStats(bas)
    if n <= 1:
        return np.zeros_like(g, dtype=bool)
    en_buyuk = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
    bas = ndi.binary_fill_holes(etiketler == en_buyuk)
    return cv2.erode(bas.astype(np.uint8), elips(asinma)).astype(bool)


def on_isleme(g):
    """Hafif Gauss + gamma 1,5."""
    return gamma_duzeltme(cv2.GaussianBlur(g, (5, 5), 0), 1.5)


def temizle(ikili, acma=5, kapama=9):
    m = ikili.astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, elips(acma))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, elips(kapama))
    return ndi.binary_fill_holes(m)


def bolge_buyut(g, tohum, tolerans):
    """Tohumdan başlayıp parlaklığı tohumun ±tolerans aralığında olan komşulara yayılır."""
    y, x = tohum
    m = np.zeros((g.shape[0] + 2, g.shape[1] + 2), np.uint8)
    bayraklar = 4 | cv2.FLOODFILL_FIXED_RANGE | cv2.FLOODFILL_MASK_ONLY | (255 << 8)
    tol = float(tolerans)
    cv2.floodFill(g.copy(), m, (int(x), int(y)), 0, loDiff=tol, upDiff=tol, flags=bayraklar)
    return m[1:-1, 1:-1] > 0


def bolge_buyut2(g, tohum, k, pencere=15):
    """Uyarlamalı tolerans: k × (tohum çevresindeki standart sapma)."""
    y, x = tohum
    r = pencere // 2
    yama = g[max(0, y - r):y + r + 1, max(0, x - r):x + r + 1].astype(np.float64)
    tol = max(2.0, k * yama.std())
    g2 = g.copy()
    g2[y, x] = int(np.median(yama))
    return bolge_buyut(g2, tohum, tol)


def bilesen_sec(maske, tohum, min_alan=100):
    """Tohumun üstündeki (yoksa ona en yakın) adayı seçer."""
    n, et, st, merkez = cv2.connectedComponentsWithStats(maske.astype(np.uint8))
    if n <= 1:
        return np.zeros_like(maske, dtype=bool)
    y, x = tohum
    if et[y, x] > 0:
        return et == et[y, x]
    uzaklik = [np.hypot(merkez[i][0] - x, merkez[i][1] - y)
               if st[i, cv2.CC_STAT_AREA] >= min_alan else np.inf
               for i in range(1, n)]
    if np.isinf(min(uzaklik)):
        return np.zeros_like(maske, dtype=bool)
    return et == 1 + int(np.argmin(uzaklik))


def klasik_segment(g, tohum, k):
    """Klasik hat: beyin maskesi → ön işleme → uyarlamalı bölge büyütme → morfoloji → seçim."""
    beyin = beyin_maskesi(g)
    on = on_isleme(g)
    return bilesen_sec(temizle(bolge_buyut2(on, tohum, k) & beyin), tohum)


def dice(tahmin, gercek):
    kesisim = np.logical_and(tahmin, gercek).sum()
    toplam = tahmin.sum() + gercek.sum()
    return 2 * kesisim / toplam if toplam > 0 else 1.0


# =============================================================================
# 2) YAPAY ZEKÂ: U-Net (eğitimdeki mimarinin aynısı)
# =============================================================================
class CiftKonv(nn.Module):
    def __init__(self, giris, cikis):
        super().__init__()
        self.blok = nn.Sequential(
            nn.Conv2d(giris, cikis, 3, padding=1), nn.BatchNorm2d(cikis), nn.ReLU(inplace=True),
            nn.Conv2d(cikis, cikis, 3, padding=1), nn.BatchNorm2d(cikis), nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.blok(x)


class UNet(nn.Module):
    def __init__(self, k=16):
        super().__init__()
        self.havuz = nn.MaxPool2d(2)
        self.e1 = CiftKonv(1, k)
        self.e2 = CiftKonv(k, 2 * k)
        self.e3 = CiftKonv(2 * k, 4 * k)
        self.e4 = CiftKonv(4 * k, 8 * k)
        self.dip = CiftKonv(8 * k, 16 * k)
        self.b4 = nn.ConvTranspose2d(16 * k, 8 * k, 2, stride=2); self.d4 = CiftKonv(16 * k, 8 * k)
        self.b3 = nn.ConvTranspose2d(8 * k, 4 * k, 2, stride=2);  self.d3 = CiftKonv(8 * k, 4 * k)
        self.b2 = nn.ConvTranspose2d(4 * k, 2 * k, 2, stride=2);  self.d2 = CiftKonv(4 * k, 2 * k)
        self.b1 = nn.ConvTranspose2d(2 * k, k, 2, stride=2);      self.d1 = CiftKonv(2 * k, k)
        self.son = nn.Conv2d(k, 1, 1)

    def forward(self, x):
        s1 = self.e1(x)
        s2 = self.e2(self.havuz(s1))
        s3 = self.e3(self.havuz(s2))
        s4 = self.e4(self.havuz(s3))
        d = self.dip(self.havuz(s4))
        d = self.d4(torch.cat([self.b4(d), s4], 1))
        d = self.d3(torch.cat([self.b3(d), s3], 1))
        d = self.d2(torch.cat([self.b2(d), s2], 1))
        d = self.d1(torch.cat([self.b1(d), s1], 1))
        return self.son(d)


def model_yukle(yol="tumor_unet.pt"):
    """Ağırlıkları CPU'ya yükler.
    map_location="cpu": model GPU'da eğitildi; arayüz ekran kartı olmayan bilgisayarlarda da
    çalışsın diye tensörleri CPU belleğine taşıyarak açıyoruz."""
    model = UNet()
    durum = torch.load(yol, map_location="cpu")
    if isinstance(durum, dict) and "model" in durum:      # kayıt {"model": ...} biçimindeyse
        durum = durum["model"]
    try:
        model.load_state_dict(durum)                       # katman adları birebir aynıysa
    except RuntimeError:
        # Notebook'taki katman adları farklıysa: parametre sayısı ve sırası aynı olduğu için
        # ağırlıkları sırayla, şekilleri tutarak eşleştiriyoruz.
        hedef = model.state_dict()
        if len(hedef) != len(durum) or any(a.shape != b.shape for a, b in zip(hedef.values(), durum.values())):
            raise RuntimeError("tumor_unet.pt bu U-Net mimarisiyle uyuşmuyor. "
                               "Notebook'taki CiftKonv ve UNet sınıflarını app.py'ye kopyalayın.")
        model.load_state_dict(dict(zip(hedef.keys(), durum.values())))
    model.eval()   # BatchNorm'u tahmin moduna alır (eğitimdeki istatistikleri kullanır)
    return model


MODEL = model_yukle()


def yz_tahmin(g):
    """512x512 görüntü → 512x512 tümör maskesi. Tohum yok, tamamen otomatik."""
    x = cv2.resize(g, (YZ_BOYUT, YZ_BOYUT), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    with torch.no_grad():
        logit = MODEL(torch.from_numpy(x)[None, None])
        logit = F.interpolate(logit, size=(BOYUT, BOYUT), mode="bilinear", align_corners=False)
    return torch.sigmoid(logit)[0, 0].numpy() > 0.5


# =============================================================================
# 3) ÇİZİM YARDIMCILARI
# =============================================================================
def kontur_ciz(g, maskeler, tohum=None):
    rgb = cv2.cvtColor(g, cv2.COLOR_GRAY2RGB)
    for m, renk in maskeler:
        if m is not None and m.any():
            konturlar, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(rgb, konturlar, -1, renk, 2)
    if tohum is not None:
        y, x = tohum
        cv2.drawMarker(rgb, (int(x), int(y)), (0, 255, 255), cv2.MARKER_CROSS, 22, 2)
    return rgb


def en_buyuk_bolge(m):
    n, et, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8))
    if n <= 1:
        return m
    return et == 1 + np.argmax(st[1:, cv2.CC_STAT_AREA])


def alan_mm2(m):
    return m.sum() * PIKSEL_MM ** 2


def gri_512(img):
    """Yüklenen herhangi bir görüntüyü 512x512 gri uint8'e çevirir."""
    if img.ndim == 3:
        if img.shape[2] == 4:
            img = cv2.cvtColor(img, cv2.COLOR_RGBA2GRAY)
        else:
            img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    if img.dtype != np.uint8:
        img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    return cv2.resize(img, (BOYUT, BOYUT), interpolation=cv2.INTER_AREA)


# =============================================================================
# 4) UYGULAMA MANTIĞI
# =============================================================================
def goruntu_hazirla(g, m, baslik):
    yz = yz_tahmin(g)
    md = f"### {baslik}\n" + ("🔴 Kırmızı çizgi: **uzman sınırı**" if m is not None
                              else "⚪ Yüklenen görüntü: uzman maskesi yok, Dice hesaplanamaz.")
    seg_md = "👆 **Soldaki görüntüde tümörün üstüne tıklayın**, klasik yöntem o noktadan başlasın."
    return (g, m, md, kontur_ciz(g, [(m, KIRMIZI)]), None,
            kontur_ciz(g, [(m, KIRMIZI), (yz, SARI)]), seg_md)


def test_sec(sira):
    sira = int(sira)
    g, m = ORNEK_GORUNTULER[sira], ORNEK_MASKELER[sira]
    tur = ETIKET_ADLARI[int(ORNEK_ETIKETLER[sira])]
    return goruntu_hazirla(g, m, f"Test görüntüsü #{int(ORNEK_INDISLER[sira])} · {tur}")


def kendi_yukle(img):
    if img is None:
        return [gr.update()] * 7
    return goruntu_hazirla(gri_512(img), None, "Yüklenen görüntü")


def on_isle(g, m, sigma, filtre, guc, kontrast):
    if g is None:
        return None, None, "", None
    sigma, guc = int(sigma), int(guc)
    giris = gurultu_ekle(g, sigma) if sigma > 0 else g
    t0 = time.perf_counter()
    f_sonuc = filtre_uygula(filtre, giris, guc)
    isl = kontrast_uygula(kontrast, f_sonuc)
    sure = (time.perf_counter() - t0) * 1000

    bas = bas_maskesi(g)
    satirlar = ["| Ölçü | Değer |", "|---|---|", f"| İşlem süresi | {sure:.0f} ms |"]
    if sigma > 0:
        satirlar.append(f"| PSNR (filtre sonrası) | {peak_signal_noise_ratio(g, f_sonuc, data_range=255):.1f} dB |")
        satirlar.append(f"| SSIM (filtre sonrası) | {structural_similarity(g, f_sonuc, data_range=255):.3f} |")
    if m is not None:
        c0, c1 = tumor_kontrasti(g, m, bas), tumor_kontrasti(isl, m, bas)
        ok = "🟢" if c1 > c0 else "🔴"
        satirlar.append(f"| Tümör kontrastı C | {c0:.3f} → **{c1:.3f}** {ok} |")

    fig = Figure(figsize=(6, 3))
    ax = fig.subplots()
    ax.hist(giris[bas], bins=64, range=(0, 255), alpha=0.5, color="gray", label="Giriş")
    ax.hist(isl[bas], bins=64, range=(0, 255), alpha=0.5, color="tab:blue", label="İşlenmiş")
    ax.set_title("Histogram (kafa içi)")
    ax.legend()
    fig.tight_layout()
    return giris, isl, "\n".join(satirlar), fig


def tikla(g, m, k, temizle_yz, evt: gr.SelectData):
    if g is None:
        return None, None, None, ""
    x, y = evt.index
    tohum = (int(np.clip(y, 0, BOYUT - 1)), int(np.clip(x, 0, BOYUT - 1)))

    t0 = time.perf_counter()
    klasik = klasik_segment(g, tohum, float(k))
    t_k = (time.perf_counter() - t0) * 1000

    t0 = time.perf_counter()
    yz = yz_tahmin(g)
    if temizle_yz:
        yz = en_buyuk_bolge(yz)
    t_y = (time.perf_counter() - t0) * 1000

    satirlar = ["| | 🟢 Klasik (bölge büyütme) | 🟡 Yapay zekâ (U-Net) |", "|---|---|---|",
                "| Yardım | Tıklanan nokta | Yok, tamamen otomatik |",
                f"| Tümör alanı | {alan_mm2(klasik):.0f} mm² | {alan_mm2(yz):.0f} mm² |",
                f"| Süre | {t_k:.0f} ms | {t_y:.0f} ms |"]
    if m is not None:
        satirlar.insert(3, f"| **Dice** (uzmana göre) | **{dice(klasik, m):.3f}** | **{dice(yz, m):.3f}** |")
        satirlar.append(f"| Uzman tümör alanı | {alan_mm2(m):.0f} mm² | |")
    return (kontur_ciz(g, [(m, KIRMIZI)], tohum),
            kontur_ciz(g, [(m, KIRMIZI), (klasik, YESIL)], tohum),
            kontur_ciz(g, [(m, KIRMIZI), (yz, SARI)]),
            "\n".join(satirlar))


# =============================================================================
# 5) ARAYÜZ
# =============================================================================
UYARI = """
> ⚠️ **Tıbbi uyarı:** Bu uygulama bir üniversite dersi projesidir ve yalnızca **eğitim ve araştırma amaçlıdır**.
> **Tıbbi teşhis, tedavi veya klinik karar için kullanılamaz.** Sonuçlar hatalı olabilir.
>
> 🔒 **Gizlilik:** Yüklediğiniz görüntüler yalnızca işlem sırasında bellekte tutulur, **hiçbir yere kaydedilmez**.
> Yine de kimlik bilgisi içeren gerçek hasta görüntüleri yüklemeyin.
"""

SONUC_MD = """
### 30 test görüntüsünde ortalama Dice (1 = uzmanla birebir aynı)

| Yöntem | Yardım | Ortalama Dice | Glioma | Hipofiz | Meningioma |
|---|---|---|---|---|---|
| **Yapay zekâ (U-Net)** | Yok | **0,757** | 0,605 | 0,870 | 0,796 |
| Klasik: uyarlamalı bölge büyütme | Tıklama | 0,599 | 0,496 | 0,606 | 0,696 |
| Klasik: sabit toleranslı bölge büyütme | Tıklama | 0,558 | 0,267 | 0,675 | 0,731 |
| Klasik: otomatik (Otsu + morfoloji) | Yok | 0,208 | 0,076 | 0,177 | 0,371 |

**Wilcoxon işaretli sıralar testi:** U-Net, kendisine tıklayarak yardım edilen uyarlamalı bölge
büyütmeyi 30 görüntünün 23'ünde geçti (p = 0,009). En zor tür, sınırı belirsiz olan glioma.

**Diğer bulgular (Modül 1–2):**
- Tümör kenarını en iyi **Gauss** filtresi korudu; genel SSIM'de **medyan** filtre öndeydi.
- **Kontrast germe** tümörü 30 görüntünün 30'unda daha belirgin yaptı; **global histogram eşitleme** ise 25'inde silikleştirdi.
- Ön işleme segmentasyonu anlamlı biçimde iyileştirmedi (30 görüntünün yalnızca 11'inde daha iyi).

**Model:** Sıfırdan yazılmış U-Net (1,9 milyon parametre), 2.024 kesitle, hasta bazında ayrılmış veriyle eğitildi
(test hastaları eğitimde yok). 256×256 çözünürlük, 50 epok (en iyi doğrulama Dice'ı 0,715 ile 33. epok seçildi),
BCE + Dice kaybı, sabit rastgelelik tohumu (42).

**Veri:** Jun Cheng, *brain tumor dataset*, Figshare, DOI: 10.6084/m9.figshare.1512427 (CC BY 4.0).
"""

secenekler = [(f"#{int(ORNEK_INDISLER[s])} · {ETIKET_ADLARI[int(ORNEK_ETIKETLER[s])]}", s)
              for s in range(len(ORNEK_INDISLER))]

TEMA = gr.themes.Soft()   # Gradio 6: tema artık launch() içinde veriliyor

with gr.Blocks(title="Beyin MR Tümör İyileştirme") as demo:
    durum_g, durum_m = gr.State(), gr.State()

    gr.Markdown("""
# 🧠 Beyin MR'ında Tümör Bölgesi İyileştirme
**Klasik görüntü işleme ile yapay zekânın karşılaştırması** · *Tumor region enhancement in brain MRI: classical image processing vs. deep learning*
""")
    gr.Markdown(UYARI)

    with gr.Row():
        secim = gr.Dropdown(choices=secenekler, value=0, label="📂 Test görüntüsü seçin", scale=2)
        yukleme = gr.Image(label="📤 veya kendi MR görüntünüzü yükleyin", type="numpy", height=160, scale=1)
    bilgi = gr.Markdown()

    with gr.Tabs():
        with gr.Tab("1 · Gürültü ve Kontrast"):
            with gr.Row():
                sigma = gr.Slider(0, 30, value=0, step=10, label="Yapay gürültü (σ)")
                filtre = gr.Dropdown(["Yok", "Gauss", "Medyan", "Bilateral", "NLM"], value="Gauss", label="Filtre")
                guc = gr.Slider(1, 5, value=2, step=1, label="Filtre gücü")
                kontrast = gr.Dropdown(["Yok", "HE", "CLAHE", "Germe", "Gamma"], value="Germe", label="Kontrast")
            with gr.Row():
                out_giris = gr.Image(label="Giriş", height=380)
                out_isl = gr.Image(label="İşlenmiş", height=380)
            with gr.Row():
                metrik = gr.Markdown()
                hist = gr.Plot()

        with gr.Tab("2 · Segmentasyon: Klasik vs Yapay Zekâ"):
            seg_md = gr.Markdown()
            with gr.Row():
                tik_img = gr.Image(label="👆 Tümöre tıklayın", interactive=False, height=380)
                out_klasik = gr.Image(label="🟢 Klasik: uyarlamalı bölge büyütme", height=380)
                out_yz = gr.Image(label="🟡 Yapay zekâ: U-Net", height=380)
            with gr.Row():
                k = gr.Slider(1.0, 4.0, value=EN_IYI_K, step=0.5, label="Klasik yöntem toleransı (k)")
                temizle_yz = gr.Checkbox(value=False,
                                         label="Yapay zekâ: sadece en büyük bölgeyi tut (sahte lekeleri temizle)")

        with gr.Tab("3 · Sonuçlar ve Yöntem"):
            gr.Markdown(SONUC_MD)

    hazirlik = [durum_g, durum_m, bilgi, tik_img, out_klasik, out_yz, seg_md]
    on_girdi = [durum_g, durum_m, sigma, filtre, guc, kontrast]
    on_cikti = [out_giris, out_isl, metrik, hist]

    secim.change(test_sec, secim, hazirlik).then(on_isle, on_girdi, on_cikti)
    yukleme.upload(kendi_yukle, yukleme, hazirlik).then(on_isle, on_girdi, on_cikti)
    demo.load(test_sec, secim, hazirlik).then(on_isle, on_girdi, on_cikti)
    for b in [sigma, filtre, guc, kontrast]:
        b.change(on_isle, on_girdi, on_cikti)
    tik_img.select(tikla, [durum_g, durum_m, k, temizle_yz], [tik_img, out_klasik, out_yz, seg_md])

if __name__ == "__main__":
    demo.launch(theme=TEMA)
