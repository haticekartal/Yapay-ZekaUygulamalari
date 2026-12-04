import numpy as np
import matplotlib.pyplot as plt

# -5 ile 5 arasında eşit aralıklı 100 sayı oluştur
z = np.linspace(-5, 5, 100)

# 0 ile z değerlerini karşılaştır ve büyük olanı seç
# Negatif değerler 0 olur, pozitif değerler değişmez
y = np.maximum(0, z)

# ReLU grafiğini yeşil renkte çiz
plt.plot(z, y, color="green")

# Grafiğin başlığını belirle
plt.title("ReLU Aktivasyon Fonksiyonu")

# Eksenleri isimlendir
plt.xlabel("Girdi (z)")
plt.ylabel("Çıktı")

# Izgara çizgilerini göster
plt.grid()

# Grafiği ekrana getir
plt.show()