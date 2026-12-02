# =============================================================================
# README ve sunum için görselleri üretir. Hepsi images/ klasörüne kaydedilir:
#   1) arayuz_1_gurultu_kontrast.png, arayuz_2_segmentasyon.png, arayuz_3_sonuclar.png
#      → arayüzün ekran görüntüleri (Chrome veya Edge görünmez modda açılıp çekilir)
#   2) galeri.png        → U-Net'in en iyi ve en kötü 3 tahmini, klasik yöntemle yan yana
#   3) sonuclar_grafik.png → yöntemlerin tümör türüne göre Dice skorları
#
# Çalıştırma (app.py ile aynı klasörde, sanal ortam açıkken):
#   python gorsel_uret.py
# =============================================================================

import base64
import json
import os
import shutil
import socket
import subprocess
import tempfile
import time
import urllib.request

import matplotlib
matplotlib.use("Agg")                     # pencere açmadan doğrudan dosyaya çiz
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

import app                                # model, örnek görüntüler ve arayüz buradan gelir

KLASOR = "images"
os.makedirs(KLASOR, exist_ok=True)
PORT = 7870                               # açık olan diğer arayüzlerle çakışmasın diye farklı kapı


def tohum_noktasi(m):
    """Uzman maskesinin ağırlık merkezi: kullanıcının tümörün ortasına tıklamasını taklit eder."""
    ys, xs = np.where(m)
    return int(ys.mean()), int(xs.mean())


# =============================================================================
# 1) GALERİ: en iyi ve en kötü 3 örnek
# =============================================================================
def galeri():
    print("Galeri: 30 test görüntüsünde klasik yöntem ve U-Net çalışıyor...")
    satirlar = []
    for s in range(len(app.ORNEK_INDISLER)):
        g, m = app.ORNEK_GORUNTULER[s], app.ORNEK_MASKELER[s]
        t = tohum_noktasi(m)
        kl = app.klasik_segment(g, t, app.EN_IYI_K)
        yz = app.yz_tahmin(g)
        satirlar.append({"s": s, "g": g, "m": m, "t": t, "kl": kl, "yz": yz,
                         "tur": app.ETIKET_ADLARI[int(app.ORNEK_ETIKETLER[s])],
                         "d_kl": app.dice(kl, m), "d_yz": app.dice(yz, m)})

    # Kontrol: notebook'taki sonuçlarla aynı mı? (U-Net 0,757 · klasik 0,599 olmalı)
    print(f"  Ortalama Dice → U-Net {np.mean([r['d_yz'] for r in satirlar]):.3f} · "
          f"Klasik {np.mean([r['d_kl'] for r in satirlar]):.3f}")

    sirali = sorted(satirlar, key=lambda r: r["d_yz"])       # U-Net Dice'a göre küçükten büyüğe
    gruplar = [("En iyi", sirali[-3:][::-1]), ("En kötü", sirali[:3])]

    fig, axlar = plt.subplots(2, 3, figsize=(13, 10.6))
    for satir, (ad, grup) in enumerate(gruplar):
        for sutun, r in enumerate(grup):
            rgb = app.kontur_ciz(r["g"], [(r["m"], app.KIRMIZI), (r["kl"], app.YESIL),
                                          (r["yz"], app.SARI)], r["t"])
            # Tümörün çevresini yakınlaştır: uzman maskesinin kutusu + pay
            ys, xs = np.where(r["m"])
            boy = max(ys.max() - ys.min(), xs.max() - xs.min())
            pay = max(60, int(boy * 0.6))
            cy, cx = (ys.max() + ys.min()) // 2, (xs.max() + xs.min()) // 2
            yar = boy // 2 + pay
            y0, y1 = max(0, cy - yar), min(512, cy + yar)
            x0, x1 = max(0, cx - yar), min(512, cx + yar)
            ax = axlar[satir, sutun]
            ax.imshow(rgb[y0:y1, x0:x1])
            ax.set_title(f"{ad} #{sutun + 1} · {r['tur']}\n"
                         f"U-Net Dice {r['d_yz']:.2f}  ·  Klasik Dice {r['d_kl']:.2f}", fontsize=11)
            ax.axis("off")

    lejant = [Line2D([0], [0], color=np.array(c) / 255, lw=3, label=l) for c, l in
              [(app.KIRMIZI, "Uzman (doğru cevap)"), (app.YESIL, "Klasik: bölge büyütme"),
               (app.SARI, "Yapay zekâ: U-Net"), ((0, 255, 255), "Tıklanan nokta (tohum)")]]
    fig.legend(handles=lejant, loc="lower center", ncol=4, fontsize=11, frameon=False)
    fig.suptitle("U-Net'in en başarılı ve en başarısız 3 tahmini (30 test görüntüsü)", fontsize=14)
    fig.subplots_adjust(left=0.02, right=0.98, top=0.9, bottom=0.07, wspace=0.06, hspace=0.25)
    fig.savefig(os.path.join(KLASOR, "galeri.png"), dpi=110)
    plt.close(fig)
    print("  images/galeri.png kaydedildi")


# =============================================================================
# 2) SONUÇ GRAFİĞİ (sayılar notebook'taki 30 test görüntüsü sonuçları)
# =============================================================================
def sonuc_grafigi():
    turler = ["Ortalama", "Glioma", "Hipofiz", "Meningioma"]
    sonuclar = {
        "Yapay zekâ (U-Net)":       [0.757, 0.605, 0.870, 0.796],
        "Uyarlamalı bölge büyütme": [0.599, 0.496, 0.606, 0.696],
        "Sabit bölge büyütme":      [0.558, 0.267, 0.675, 0.731],
        "Otomatik (Otsu+morfoloji)": [0.208, 0.076, 0.177, 0.371],
    }
    renkler = ["#2a6fdb", "#2fa36b", "#8bc9a3", "#b0b0b0"]
    x = np.arange(len(turler))
    gen = 0.2
    fig, ax = plt.subplots(figsize=(10, 4.8))
    for i, (ad, degerler) in enumerate(sonuclar.items()):
        cubuk = ax.bar(x + (i - 1.5) * gen, degerler, gen, label=ad, color=renkler[i])
        ax.bar_label(cubuk, fmt="%.2f", fontsize=8, padding=2)
    ax.set_xticks(x, turler)
    ax.set_ylabel("Dice (1 = uzmanla birebir aynı)")
    ax.set_ylim(0, 1)
    ax.set_title("30 test görüntüsünde segmentasyon başarısı")
    ax.legend(fontsize=9, loc="upper left", ncol=2, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(KLASOR, "sonuclar_grafik.png"), dpi=120)
    plt.close(fig)
    print("  images/sonuclar_grafik.png kaydedildi")


# =============================================================================
# 3) ARAYÜZ EKRAN GÖRÜNTÜLERİ
# Tarayıcıyı görünmez (headless) modda açıp "Chrome DevTools Protocol" ile yönetiyoruz:
# sayfayı aç → sekmeye tıkla → tümöre tıkla → ekran görüntüsü al.
# Bu protokol WebSocket üzerinden konuşuyor; ek paket kurmamak için küçük bir istemci yazdık.
# =============================================================================
class WebSocket:
    def __init__(self, url):
        hostport, yol = url[len("ws://"):].split("/", 1)
        host, port = hostport.split(":")
        self.s = socket.create_connection((host, int(port)), timeout=60)
        anahtar = base64.b64encode(os.urandom(16)).decode()
        istek = (f"GET /{yol} HTTP/1.1\r\nHost: {hostport}\r\nUpgrade: websocket\r\n"
                 f"Connection: Upgrade\r\nSec-WebSocket-Key: {anahtar}\r\nSec-WebSocket-Version: 13\r\n\r\n")
        self.s.sendall(istek.encode())
        cevap = b""
        while b"\r\n\r\n" not in cevap:
            cevap += self.s.recv(1)
        if b" 101 " not in cevap.split(b"\r\n")[0]:
            raise RuntimeError(cevap.decode(errors="ignore"))
        self.sira = 0

    def _oku(self, n):
        buf = bytearray()
        while len(buf) < n:
            parca = self.s.recv(n - len(buf))
            if not parca:
                raise ConnectionError("bağlantı kapandı")
            buf += parca
        return bytes(buf)

    def _gonder(self, metin):
        veri = metin.encode()
        bas = bytearray([0x81])
        n = len(veri)
        if n < 126:
            bas.append(0x80 | n)
        elif n < 65536:
            bas.append(0x80 | 126); bas += n.to_bytes(2, "big")
        else:
            bas.append(0x80 | 127); bas += n.to_bytes(8, "big")
        maske = os.urandom(4)
        bas += maske
        self.s.sendall(bytes(bas) + bytes(b ^ maske[i % 4] for i, b in enumerate(veri)))

    def _al(self):
        parcalar = []
        while True:
            b1, b2 = self._oku(2)
            n = b2 & 0x7F
            if n == 126:
                n = int.from_bytes(self._oku(2), "big")
            elif n == 127:
                n = int.from_bytes(self._oku(8), "big")
            if b2 & 0x80:
                self._oku(4)
            yuk = self._oku(n)
            kod = b1 & 0x0F
            if kod == 8:
                raise ConnectionError("tarayıcı bağlantıyı kapattı")
            if kod in (9, 10):
                continue
            parcalar.append(yuk)
            if b1 & 0x80:
                return b"".join(parcalar).decode()

    def komut(self, yontem, **parametreler):
        self.sira += 1
        benim = self.sira
        self._gonder(json.dumps({"id": benim, "method": yontem, "params": parametreler}))
        while True:
            mesaj = json.loads(self._al())
            if mesaj.get("id") == benim:
                if "error" in mesaj:
                    raise RuntimeError(mesaj["error"])
                return mesaj.get("result", {})


def tarayici_bul():
    adaylar = [r"%ProgramFiles%\Google\Chrome\Application\chrome.exe",
               r"%ProgramFiles(x86)%\Google\Chrome\Application\chrome.exe",
               r"%LocalAppData%\Google\Chrome\Application\chrome.exe",
               r"%ProgramFiles(x86)%\Microsoft\Edge\Application\msedge.exe",
               r"%ProgramFiles%\Microsoft\Edge\Application\msedge.exe"]
    for a in adaylar:
        yol = os.path.expandvars(a)
        if os.path.exists(yol):
            return yol
    return shutil.which("chrome") or shutil.which("msedge")


def ekran_goruntuleri():
    tarayici = tarayici_bul()
    if not tarayici:
        print("  Chrome/Edge bulunamadı, ekran görüntüleri atlandı.")
        return
    print("Ekran görüntüleri: arayüz başlatılıyor...")
    app.demo.launch(server_port=PORT, prevent_thread_lock=True, inbrowser=False, quiet=True,
                    theme=app.TEMA)
    profil = tempfile.mkdtemp()
    G, Y = 1500, 1150
    surec = subprocess.Popen([tarayici, "--headless=new", "--remote-debugging-port=9333",
                              f"--user-data-dir={profil}", f"--window-size={G},{Y}",
                              "--hide-scrollbars", "--no-first-run", "--no-default-browser-check",
                              "about:blank"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        hedefler = None
        for _ in range(60):
            try:
                hedefler = json.load(urllib.request.urlopen("http://127.0.0.1:9333/json"))
                break
            except Exception:
                time.sleep(0.5)
        sayfa = [h for h in hedefler if h["type"] == "page"][0]
        ws = WebSocket(sayfa["webSocketDebuggerUrl"])

        def boyut(yukseklik):
            ws.komut("Emulation.setDeviceMetricsOverride", width=G, height=int(yukseklik),
                     deviceScaleFactor=1, mobile=False)

        def js(ifade):
            r = ws.komut("Runtime.evaluate", expression=ifade, returnByValue=True, awaitPromise=True)
            return r.get("result", {}).get("value")

        def foto(ad):
            h = js("document.documentElement.scrollHeight") or Y
            boyut(min(int(h), 3000))
            time.sleep(1.5)
            veri = ws.komut("Page.captureScreenshot", format="png")["data"]
            with open(os.path.join(KLASOR, ad), "wb") as f:
                f.write(base64.b64decode(veri))
            boyut(Y)
            time.sleep(1)
            print(f"  images/{ad} kaydedildi")

        def sekme(metin):
            js(f"""[...document.querySelectorAll('button[role="tab"]')]
                   .find(b => b.textContent.includes('{metin}')).click()""")
            time.sleep(2)

        ws.komut("Page.enable")
        boyut(Y)
        ws.komut("Page.navigate", url=f"http://127.0.0.1:{PORT}/?__theme=light")
        time.sleep(12)                                      # model ve ilk görüntü yüklensin
        foto("arayuz_1_gurultu_kontrast.png")

        # 2. sekme: tümöre tıkla
        sekme("Segmentasyon")
        # Önce tıklanacak resmi ekranın ortasına kaydır, sonra konumunu ölç
        js("""(() => {
            const yazi = [...document.querySelectorAll('span, label, p')]
                .find(e => e.textContent.trim().endsWith('Tümöre tıklayın'));
            let blok = yazi;
            while (blok && !blok.querySelector('img')) blok = blok.parentElement;
            blok.querySelector('img').scrollIntoView({block: 'center'});
        })()""")
        time.sleep(1)
        kutu = js("""(() => {
            const yazi = [...document.querySelectorAll('span, label, p')]
                .find(e => e.textContent.trim().endsWith('Tümöre tıklayın'));
            let blok = yazi;
            while (blok && !blok.querySelector('img')) blok = blok.parentElement;
            const r = blok.querySelector('img').getBoundingClientRect();
            const img = blok.querySelector('img');
            return [r.left, r.top, r.width, r.height, img.naturalWidth, img.naturalHeight];
        })()""")
        sol, ust, gen, yuk, dg, dy = kutu
        olcek = min(gen / dg, yuk / dy)                     # resim kutuya "sığdır" modunda çiziliyor
        x0 = sol + (gen - dg * olcek) / 2
        y0 = ust + (yuk - dy * olcek) / 2
        ty, tx = tohum_noktasi(app.ORNEK_MASKELER[0])
        px, py = x0 + tx * olcek, y0 + ty * olcek
        for tur in ["mouseMoved", "mousePressed", "mouseReleased"]:
            ws.komut("Input.dispatchMouseEvent", type=tur, x=px, y=py, button="left", clickCount=1)
        time.sleep(8)                                       # klasik yöntem + U-Net çalışsın
        js("window.scrollTo(0, 0)")
        foto("arayuz_2_segmentasyon.png")

        sekme("Sonuçlar")
        foto("arayuz_3_sonuclar.png")
    except Exception as hata:
        print("  Ekran görüntüsü alınamadı:", hata)
    finally:
        surec.terminate()
        time.sleep(1)
        shutil.rmtree(profil, ignore_errors=True)
        app.demo.close()


if __name__ == "__main__":
    sonuc_grafigi()
    galeri()
    ekran_goruntuleri()
    print("Bitti. images/ klasörüne bak.")
