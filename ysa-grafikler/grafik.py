import numpy as np
import matplotlib.pyplot as plt

# Girdi, ağırlık ve bias değerlerini klavyeden al
x1 = float(input("X1 değerini giriniz: "))
x2 = float(input("X2 değerini giriniz: "))

w1 = float(input("W1 değerini giriniz: "))
w2 = float(input("W2 değerini giriniz: "))

b = float(input("Bias değerini giriniz: "))

# Nöronun ağırlıklı toplamını hesapla
z = (x1 * w1) + (x2 * w2) + b

# ReLU aktivasyon fonksiyonunu uygula
if z < 0:
    sonuc = 0
else:
    sonuc = z

# Hesaplanan değerleri iki ondalık basamakla yazdır
print(f"Z değeri: {z:.2f}")
print(f"ReLU sonucu: {sonuc:.2f}")

# Girilen z değerini de kapsayacak grafik aralığını oluştur
degerler = np.linspace(min(-5, z), max(5, z), 100)

# Grafik için ReLU değerlerini hesapla
relu = np.maximum(0, degerler)

# ReLU fonksiyonunun grafiğini çiz
plt.plot(degerler, relu, color="green", label="ReLU")

# Kullanıcının hesapladığı sonucu kırmızı noktayla göster
plt.scatter(z, sonuc, color="red", s=100,
            label="Hesaplanan sonuç")

# Grafiğin başlığını belirle
plt.title("Yapay Nöron ve ReLU")

# Eksenleri isimlendir
plt.xlabel("Girdi (z)")
plt.ylabel("Çıktı")

# Grafik isimlerini ve ızgara çizgilerini göster
plt.legend()
plt.grid()

# Grafiği ekrana getir
plt.show()