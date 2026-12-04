import numpy as np
import matplotlib.pyplot as plt

# -5 ile 5 arasında eşit aralıklı 100 sayı oluştur
z = np.linspace(-5, 5, 100)

# Hiperbolik tanjant fonksiyonunu uygula
# Çıktı değerleri -1 ile +1 arasında olur
y = np.tanh(z)

# Tanh grafiğini kırmızı renkte çiz
plt.plot(z, y, color="red")

# Grafiğin başlığını belirle
plt.title("Tanh Aktivasyon Fonksiyonu")

# Eksenleri isimlendir
plt.xlabel("Girdi (z)")
plt.ylabel("Çıktı")

# Izgara çizgilerini göster
plt.grid()

# Grafiği ekrana getir
plt.show()