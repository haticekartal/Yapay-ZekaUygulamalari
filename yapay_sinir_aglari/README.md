# Yapay Sinir Ağları — İlk Sunum Uygulamaları

Bu klasör 20 ders saatlik **ilk Yapay Sinir Ağları** sunumuna eşlik eder. Kodlar temelden başlayarak sıralanmıştır ve Türkçe yorumlar içerir.

## Kurulum (Mac / VS Code)

Proje klasöründe mevcut `.venv` ortamı etkinse:

```bash
source .venv/bin/activate
python -m pip install -r yapay_sinir_aglari/requirements.txt
python yapay_sinir_aglari/01_ysa.py
```

Klasörü tek başına açtıysanız `python -m pip install -r requirements.txt` komutunu klasör içinden çalıştırın.

## Ders sırası

| Dosya | Konu |
|---|---|
| 01_ysa.py | Girdi, ağırlık, bias, ağırlıklı toplam |
| 02_ysa.py | Eşik aktivasyonu ve tek nöron |
| 03_ysa.py | NumPy ile dot çarpımı |
| 04_ysa.py | Sigmoid, ReLU, tanh |
| 05_ysa.py | Aktivasyon grafikleri |
| 06_ysa.py | Softmax |
| 07_ysa.py | AND kapısında perceptron |
| 08_ysa.py | Perceptron ağırlıklarını öğrenme |
| 09_ysa.py | Çok katmanlı ağda ileri yayılım |
| 10_ysa.py | İlk Keras Sequential mimarisi |
| 11_ysa.py | Basit ikili sınıflandırma ve fit/predict |
| 12_ysa.py | Iris ile Keras MLP sınıflandırması |
| 13_ysa.py | Epoch, batch size, kayıp grafikleri |
| 14_ysa.py | Yeni Iris verisiyle tahmin |
| 15_ysa.py | KNN / karar ağacı / MLP karşılaştırması |

**Önerilen kullanım:** 01–09 hesaplamayı ve kavramları öğretir; 10–15 hazır modellerle eğitim, değerlendirme ve tahmin aşamasına geçer. Önceki makine öğrenmesi bilgileriyle bağlantı kurmak için 15. dosyayı en sona koyun.

**Not:** Eğitim verisiyle başarıyı test başarısı olarak sunmayın. Örnek kodların performansı ortam ve rastgeleliğe göre değişebilir. Grafik oluşturan dosyalarda pencereyi kapatarak işlemi sonlandırın.
