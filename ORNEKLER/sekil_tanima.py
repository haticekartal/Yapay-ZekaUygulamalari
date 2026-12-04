import tkinter as tk
import numpy as np
from sklearn.neural_network import MLPClassifier

# 1. Ornek cizimler: 1 = boyali, 0 = bos
ornekler = {'Kare': ['11111', '10001', '10001', '10001', '11111'], 'Üçgen': ['00100', '01010', '01010', '10001', '11111'], 'Daire': ['01110', '10001', '10001', '10001', '01110']}

# 2. Egitim verilerini hazirla
X = []
y = []
rng = np.random.default_rng(42)

for etiket, satirlar in ornekler.items():
    piksel = np.array([int(p) for satir in satirlar for p in satir])
    X.append(piksel)
    y.append(etiket)

    # Her ornegin biraz farkli cizilmis hallerini uret
    for _ in range(100):
        kopya = piksel.copy()
        indeks = rng.choice(25, size=rng.integers(0, 3), replace=False)
        kopya[indeks] = 1 - kopya[indeks]
        X.append(kopya)
        y.append(etiket)

# 3. Yapay sinir agini olustur ve egit
model = MLPClassifier(hidden_layer_sizes=(16, 8), activation="relu",
                      max_iter=1500, random_state=42)
model.fit(X, y)

# 4. Cizim ekrani
pencere = tk.Tk()
pencere.title('Şekil Dedektifi')
pencere.configure(bg="#f2edf9")
pikseller = [0] * 25
butonlar = []

def boya(i):
    pikseller[i] = 1 - pikseller[i]
    butonlar[i].configure(bg="#55418c" if pikseller[i] else "#ffffff")
    sonuc.set("Tahmin icin hazir!")

def temizle():
    for i in range(25):
        pikseller[i] = 0
        butonlar[i].configure(bg="#ffffff")
    sonuc.set("Yeni bir cizim yap.")

def ornek_goster(etiket):
    for i, p in enumerate("".join(ornekler[etiket])):
        pikseller[i] = int(p)
        butonlar[i].configure(bg="#55418c" if pikseller[i] else "#ffffff")
    sonuc.set("Tahmin Et dugmesine bas.")

def tahmin_et():
    if not any(pikseller):
        sonuc.set("Once bir cizim yap!")
        return
    tahmin = model.predict([pikseller])[0]
    olasilik = max(model.predict_proba([pikseller])[0])
    sonuc.set(f"Tahmin: {tahmin}  |  Skor: %{olasilik*100:.1f}")

tk.Label(pencere, text='Şekil Dedektifi', font=("Arial", 23, "bold"),
         bg="#f2edf9", fg="#34265c").pack(padx=25, pady=(20, 8))
tk.Label(pencere, text='Kare, üçgen veya daire çiz.', bg="#f2edf9", fg="#34265c").pack()

alan = tk.Frame(pencere, bg="#d4c9e8")
alan.pack(padx=25, pady=15)
for i in range(25):
    kare = tk.Frame(alan, width=48, height=48, bg="#ffffff",
                    highlightthickness=1, highlightbackground="#d4c9e8")
    kare.grid(row=i//5, column=i%5, padx=1, pady=1)
    kare.bind("<Button-1>", lambda event, i=i: boya(i))
    butonlar.append(kare)

ornek_alani = tk.Frame(pencere, bg="#f2edf9")
ornek_alani.pack()
for etiket in ornekler:
    tk.Button(ornek_alani, text=etiket, command=lambda e=etiket: ornek_goster(e)).pack(side="left", padx=3)

islemler = tk.Frame(pencere, bg="#f2edf9")
islemler.pack(pady=12)
tk.Button(islemler, text="Tahmin Et", command=tahmin_et).pack(side="left", padx=5)
tk.Button(islemler, text="Temizle", command=temizle).pack(side="left", padx=5)
sonuc = tk.StringVar(value="Bir cizim yap veya ornek sec.")
tk.Label(pencere, textvariable=sonuc, font=("Arial", 16, "bold"),
         bg="#f2edf9", fg="#55418c").pack(padx=15, pady=(0, 22))
pencere.mainloop()
