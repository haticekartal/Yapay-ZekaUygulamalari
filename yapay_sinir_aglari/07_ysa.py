"""07 - Bir perceptron ile AND mantık kapısı."""
def esik(z):
    return 1 if z >= 0 else 0

# AND: iki girdi de 1 olduğunda çıktı 1 olmalı.
w1, w2, bias = 1.0, 1.0, -1.5
veriler = [(0, 0), (0, 1), (1, 0), (1, 1)]
for x1, x2 in veriler:
    z = x1 * w1 + x2 * w2 + bias
    print(f"{x1} AND {x2} = {esik(z)}")
# Ağırlıklar burada elle belirlenmiştir; henüz eğitim yapılmıyor.
