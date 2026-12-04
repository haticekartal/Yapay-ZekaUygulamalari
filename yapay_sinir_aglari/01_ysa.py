"""01 - Yapay nöron: girdi, ağırlık, bias ve çıktı.
# Bir öğrencinin çalışma saati ve tekrar sayısına göre örnek puan hesaplayalım.
calisma_saati = 3
tekrar_sayisi = 2
agirlik1 = 0.6
agirlik2 = 0.4
bias = 0.5

# Nöronun ağırlıklı toplamı: z = x1*w1 + x2*w2 + b
z = calisma_saati * agirlik1 + tekrar_sayisi * agirlik2 + bias
print("Ağırlıklı toplam:", z)
print("Bu örnekte henüz aktivasyon fonksiyonu kullanılmadı.")"""



import math

# Z değerini klavyeden alalım
z = float(input("Z değerini giriniz: "))


# 1. STEP (Basamak Fonksiyonu)
if z < 0:
    step = 0
else:
    step = 1


# 2. RELU
if z < 0:
    relu = 0
else:
    relu = z


# 3. LEAKY RELU
if z < 0:
    leaky_relu = 0.01 * z
else:
    leaky_relu = z


# 4. SIGMOID
sigmoid = 1 / (1 + math.exp(-z))


# 5. TANH
tanh = math.tanh(z)


# Sonuçları ekrana yazdıralım
print("Step:", step)
print("ReLU:", relu)
print("Leaky ReLU:", leaky_relu)
print("Sigmoid:", round(sigmoid, 4))
print("Tanh:", round(tanh, 4))








import math

# 1. Girdi değerleri
x1 = float(input("1. girdi değerini giriniz: "))
x2 = float(input("2. girdi değerini giriniz: "))

# 2. Ağırlık değerleri
w1 = float(input("1. ağırlık değerini giriniz: "))
w2 = float(input("2. ağırlık değerini giriniz: "))

# 3. Bias değeri
b = float(input("Bias değerini giriniz: "))

# 4. Ağırlıklı toplam
z = (x1 * w1) + (x2 * w2) + b

print("\nZ değeri:", round(z, 4))


# 5. STEP (Basamak Fonksiyonu)
if z < 0:
    step = 0
else:
    step = 1


# 6. ReLU
if z < 0:
    relu = 0
else:
    relu = z


# 7. Leaky ReLU
if z < 0:
    leaky_relu = z * 0.01
else:
    leaky_relu = z


# 8. Sigmoid
sigmoid = 1 / (1 + math.exp(-z))


# 9. Tanh
tanh = math.tanh(z)


# 10. Sonuçları yazdıralım
print("\n--- AKTİVASYON FONKSİYONU SONUÇLARI ---")

print("Step:", step)
print("ReLU:", round(relu, 4))
print("Leaky ReLU:", round(leaky_relu, 4))
print("Sigmoid:", round(sigmoid, 4))
print("Tanh:", round(tanh, 4))