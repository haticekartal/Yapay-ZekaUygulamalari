import numpy as np
import matplotlib.pyplot as plt

# -5 ile 5 arasında eşit aralıklı 100 sayı oluştur
z = np.linspace(-5, 5, 100)

# Z değeri 0 veya daha büyükse 1, küçükse 0 döndür
y = np.where(z >= 0, 1, 0)

# Grafiği oluştur
plt.step(z, y, color="orange", where="post")

# Grafiğin başlığını belirle
plt.title("Step Aktivasyon Fonksiyonu")

# X ve Y eksenlerini isimlendir
plt.xlabel("Girdi (z)")
plt.ylabel("Çıktı")

# Izgara çizgilerini göster
plt.grid()

# Grafiği ekrana getir
plt.show()