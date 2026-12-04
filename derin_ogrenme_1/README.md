# Derin Öğrenme 1 — Python Uygulamaları

**Amaç:** Başlangıç seviyesindeki öğrenciler için derin öğrenmeye girişten MNIST rakam tanımaya kadar aşamalı ders etkinlikleri.

## Kurulum (macOS / VS Code)

Proje kökünde daha önce oluşturduğunuz sanal ortamı etkinleştirin:

```bash
source .venv/bin/activate
python -m pip install -r derin_ogrenme_1/requirements.txt
```

Ardından örnekleri sırayla çalıştırın:

```bash
python derin_ogrenme_1/01_derin_ogrenme.py
python derin_ogrenme_1/08_ilk_mnist_modeli.py
```

> 05–08, 10, 14 ve 15 numaralı örnekler MNIST veri setini kullanır. İlk çalıştırmada internet bağlantısı gerekebilir. Kayıtlı veri sonraki çalıştırmalarda tekrar indirilmez.

## Ders sırası

| Dosya | Konu |
|---|---|
| 01_derin_ogrenme.py | Nöron, ağırlık, bias |
| 02_aktivasyonlar.py | Sigmoid, ReLU, Tanh grafikleri |
| 03_katmanlar.py | Dense ve gizli katmanlar |
| 04_veri_olcekleme.py | Eğitim/test ayırma, standartlaştırma |
| 05_mnist_tanitimi.py | MNIST veri seti |
| 06_mnist_gorsellestirme.py | Rakamların görselleştirilmesi |
| 07_mnist_on_isleme.py | Normalizasyon ve Flatten |
| 08_ilk_mnist_modeli.py | İlk eğitilen ağ |
| 09_epoch_batch.py | Epoch, batch size |
| 10_loss_accuracy_grafik.py | Eğitim ve doğrulama grafikleri |
| 11_ileri_yayilim.py | İleri yayılım (NumPy) |
| 12_gradyan_mantigi.py | Gradient descent mantığı |
| 13_optimizer_ogrenme_orani.py | Öğrenme oranı karşılaştırması |
| 14_tahmin_ve_degerlendirme.py | Tahmin, classification report, confusion matrix |
| 15_modeli_kaydet_yukle.py | Model kaydetme/yükleme |

## Notlar

- Örnekler birbirinden bağımsız çalışır; 15. dosya `mnist_model.keras` dosyasını kendi klasörüne yazar.
- `accuracy` yüksek görünse bile eğitim/test ayrımı ve hatalı tahminler incelenmelidir.
- CNN, pooling, veri artırma gibi konular **Derin Öğrenme 2** bölümüne bırakılmıştır.
