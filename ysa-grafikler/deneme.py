import math

def sigmoid(z):
    # Sonuç her zaman 0 ile 1 arasındadır
    return 1 / (1 + math.exp(-z))


# Farklı girişlerle test edelim
for deger in [-4, -1, 0, 1, 4]:
    print(deger, "->", round(sigmoid(deger), 3))