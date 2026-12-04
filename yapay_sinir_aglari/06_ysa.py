"""06 - Softmax: üç sınıfa ait skorları olasılığa çevirme."""
import numpy as np

skorlar = np.array([2.0, 1.0, 0.5])
# En büyük skoru çıkarmak sayısal taşma riskini azaltır.
ustel = np.exp(skorlar - np.max(skorlar))
olasılıklar = ustel / np.sum(ustel)

siniflar = ["Kedi", "Köpek", "Kuş"]
for sinif, olasilik in zip(siniflar, olasılıklar):
    print(f"{sinif}: %{olasilik * 100:.1f}")
print("Olasılıkların toplamı:", round(float(olasılıklar.sum()), 4))
