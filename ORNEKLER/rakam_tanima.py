from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
import matplotlib.pyplot as plt

# 1797 el yazısı rakam resmi (her biri 8x8 = 64 piksel)
d = load_digits()

# 1437 resim eğitim, 360 resim test
X_train, X_test, y_train, y_test = train_test_split(
    d.data, d.target, test_size=0.2, random_state=42)

# Ağ: 64 giriş -> 32 gizli nöron -> 10 çıkış (toplam 2410 ağırlık)
model = MLPClassifier(hidden_layer_sizes=(32,), max_iter=500, random_state=42)

# Eğitim: 176 turda biter
model.fit(X_train, y_train)

# 360 test resminden 352'si doğru -> 0.978
print("Doğruluk:", model.score(X_test, y_test))

# Her turdaki hata: 5.86'dan 0.006'ya iner
plt.plot(model.loss_curve_); plt.title("Hata eğrisi"); plt.show()

# Test setindeki i numaralı resmi (0-359) ve ağın tahminini göster
i = 7
plt.imshow(X_test[i].reshape(8, 8), cmap="gray")   # 64 sayıyı 8x8 resme çevir
plt.title(f"Tahmin: {model.predict([X_test[i]])[0]}  Gerçek: {y_test[i]}")
plt.show()