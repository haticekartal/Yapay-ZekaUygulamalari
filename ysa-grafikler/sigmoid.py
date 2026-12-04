import numpy as np
import matplotlib.pyplot as plt

# -5 ile 5 arasında eşit aralıklı 100 sayı oluştur
z = np.linspace(-5, 5, 100)

# Sigmoid formülünü uygula
# np.exp(-z), e üzeri -z işlemini hesaplar
# Çıktı değerleri 0 ile 1 arasında olur
y = 1 / (1 + np.exp(-z))

# Sigmoid grafiğini mavi renkte çiz
plt.plot(z, y, color="blue")

# Grafiğin başlığını belirle
plt.title("Sigmoid Aktivasyon Fonksiyonu")

# Eksenleri isimlendir
plt.xlabel("Girdi (z)")
plt.ylabel("Çıktı")

# Izgara çizgilerini göster
plt.grid()

# Grafiği ekrana getir
plt.show()