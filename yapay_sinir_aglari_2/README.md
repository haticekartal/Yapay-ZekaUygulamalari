# Yapay Sinir Ağları 2 — Uygulama Kodları

Bu klasör **YSA sunumunun 2. kısmı** için hazırlanmıştır. İlk bölümün temel nöron/aktivasyon konularını tekrar etmeden **MLP kurma, veri hazırlama, model eğitimi, performans ve yeni tahminler** üzerinden ilerler.

## Sıralama

| Dosya | Konu |
|---|---|
| 01_ysa.py | Çok katmanlı ağ mimarisi |
| 02_ysa.py | NumPy ile ileri yayılım |
| 03_ysa.py | Eğitim/test ayırma ve standardizasyon |
| 04_ysa.py | İlk ikili sınıflandırma modeli |
| 05_ysa.py | Kayıp fonksiyonu, optimizer, metrik |
| 06_ysa.py | Eğitim/doğrulama grafikleri |
| 07_ysa.py | Learning rate etkisi |
| 08_ysa.py | Batch size etkisi |
| 09_ysa.py | GradientTape ile geri yayılım mantığı |
| 10_ysa.py | Iris MLP eğitimi ve değerlendirme |
| 11_ysa.py | Karışıklık matrisi |
| 12_ysa.py | EarlyStopping |
| 13_ysa.py | Dropout katmanı |
| 14_ysa.py | Model kaydetme/yükleme ve yeni veri tahmini |
| 15_ysa.py | Meme kanseri veri setiyle sınıflandırma mini projesi |

## macOS / VS Code

Projenin kökünde oluşturduğunuz `.venv` ortamını etkinleştirin:

```bash
source .venv/bin/activate
python -m pip install -r yapay_sinir_aglari_2/requirements.txt
python yapay_sinir_aglari_2/01_ysa.py
```

Kodları sırayla çalıştırın. `06`, `07`, `11`, `12` kodları grafik penceresi açar. `14` çalıştırılınca `kaydedilen_modeller` klasörü oluşturulur.

**Not:** Küçük örnek veriler yalnızca kavram öğretmek içindir. Modellerin çıktıları rastgele başlatma ve çalışma ortamına göre değişebilir.
