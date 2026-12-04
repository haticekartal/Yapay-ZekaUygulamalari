# Derin Öğrenme 2 — Uygulama Kodları

Bu klasör derslerde **temelden uygulamaya** ilerlemek için hazırlanmıştır. Python dosyaları birbirinden bağımsız çalışır ve Türkçe açıklamalar içerir.

## İçerik

| Dosya | Amaç |
|---|---|
| 01_goruntu_ve_piksel.py | Görüntülerin sayı matrisi olduğunu gösterme |
| 02_evrisim_filtresi.py | CNN öncesi filtre/evrişim hesabı |
| 03_pooling_mantigi.py | Max pooling'i elle hesaplama |
| 04_conv2d_keras.py | Keras ile CNN katmanlarını tanıma |
| 05_mnist_cnn_veri_hazirlama.py | MNIST ve boyut dönüşümü |
| 06_mnist_cnn_egitimi.py | CNN eğitim ve test |
| 07_cnn_egitim_grafikleri.py | Loss/accuracy grafiklerini yorumlama |
| 08_cnn_tahmin_gorseli.py | Görsel tahmin sonuçlarını inceleme |
| 09_veri_artirma.py | Rastgele dönüşümlerle veri artırma |
| 10_early_stopping_dropout.py | Overfitting'i azaltma teknikleri |
| 11_cnn_kaydet_yukle.py | Model kaydetme ve yükleme |
| 12_rnn_sirali_veri.py | RNN'in giriş yapısı |
| 13_rnn_sayi_dizisi_tahmini.py | Basit RNN ile sayı dizisi |
| 14_lstm_zaman_serisi.py | LSTM ile zaman serisi |
| 15_proje_fashion_mnist_cnn.py | Kıyafet sınıflandırma mini projesi |

## Mac / VS Code kurulumu

Projenin ana klasöründeyken (önceki kurulumda oluşturduğun `.venv` mevcutsa):

```bash
source .venv/bin/activate
python -m pip install -r derin_ogrenme_2/requirements.txt
python derin_ogrenme_2/01_goruntu_ve_piksel.py
```

VS Code'da `Python: Select Interpreter` ile `.venv/bin/python` seç.

**Notlar**
- `05`–`11` için MNIST, `15` için Fashion-MNIST veri seti ilk kullanımda indirilebilir; internet erişimi gerekir. Sonraki çalıştırmalarda çoğunlukla önbellekten okunur.
- Eğitim süresi cihazına göre değişir; CPU üzerinde de çalışır. Dersin hızına göre `epochs` ve örnek sayılarını azaltabilirsin.
- `11` model dosyası olarak `cnn_rakam_modeli.keras` üretir.
- `13` ve `14` sentetik verilerle öğretici örneklerdir; tahminler yaklaşık olabilir.
- Bu klasörde basitten başlayarak CNN ve ardından RNN/LSTM işlenir; gerçek uygulamalarda veri hazırlama ve model değerlendirmesi ayrıca önemlidir.
