import numpy as np
import matplotlib.pyplot as plt
from sklearn.neural_network import MLPClassifier

renkler = np.array([
    [255,255,255],[0,0,0],[255,0,0],[0,0,255],[255,255,0],[0,128,0],
    [255,192,203],[128,0,128],[255,165,0],[0,255,255],[139,69,19],[211,211,211],
    [0,0,128],[144,238,144],[105,105,105],[255,215,0]]) / 255
yazi = np.array([0,1,1,1,0,1, 0,1,0,0,1,0, 1,0,1,0])   # 1 = beyaz yazı, 0 = siyah yazı

model = MLPClassifier(hidden_layer_sizes=(8,), solver="lbfgs",
                      max_iter=2000, random_state=42).fit(renkler, yazi)

yeni = np.random.rand(12, 3)          # 12 rastgele renk
tahmin = model.predict(yeni)

plt.figure(figsize=(10, 3))
for k in range(12):
    plt.subplot(2, 6, k + 1)
    plt.gca().set_facecolor(yeni[k])
    plt.text(0.5, 0.5, "Merhaba", ha="center", va="center",
             color="white" if tahmin[k] == 1 else "black")
    plt.xticks([]); plt.yticks([])
plt.show()