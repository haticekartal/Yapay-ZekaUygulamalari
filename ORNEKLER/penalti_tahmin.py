import tkinter as tk
import math
import random

# Tek yapay nöron: elle belirlenen ağırlıklar ve bias
w1, w2, w3 = 0.4, 0.6, -0.5
bias = -3

pencere = tk.Tk()
pencere.title('AI Penaltı Oyunu')
pencere.configure(bg='#f1f5f9')
pencere.resizable(False, False)

tk.Label(pencere, text='AI PENALTI OYUNU', font=('Arial', 22, 'bold'), bg='#f1f5f9').pack(pady=12)
saha = tk.Canvas(pencere, width=500, height=280, bg='#438a58', highlightthickness=0)
saha.pack(padx=20)
for x in range(0, 500, 100):
    saha.create_rectangle(x, 0, x+50, 280, fill='#4c985f', outline='')
saha.create_rectangle(30, 55, 470, 265, outline='white', width=2)
saha.create_rectangle(100, 55, 400, 185, outline='white', width=2)
# Kale ve ağ
for x in range(130, 371, 20):
    saha.create_line(x, 20, x, 105, fill='#b5d7bf')
for y in range(20, 106, 17):
    saha.create_line(130, y, 370, y, fill='#b5d7bf')
saha.create_rectangle(130, 20, 370, 105, outline='white', width=5)
# Kaleci
saha.create_oval(239, 35, 261, 57, fill='#f2c5a0', outline='')
saha.create_rectangle(236, 57, 264, 88, fill='#f4c84e', outline='')
saha.create_line(236, 62, 215, 49, fill='#f4c84e', width=9)
saha.create_line(264, 62, 285, 49, fill='#f4c84e', width=9)
saha.create_line(243, 88, 233, 105, fill='#243447', width=8)
saha.create_line(257, 88, 267, 105, fill='#243447', width=8)
# Top
top = saha.create_oval(238, 223, 262, 247, fill='white', outline='#263238', width=2)

# Kullanıcıdan üç giriş al
ayarlar = []
for ad, ilk in [('Şut gücü', 8), ('İsabet becerisi', 7), ('Kaleci becerisi', 4)]:
    kaydirici = tk.Scale(pencere, from_=0, to=10, orient='horizontal', length=380,
                         label=ad, bg='#f1f5f9', highlightthickness=0)
    kaydirici.set(ilk)
    kaydirici.pack()
    ayarlar.append(kaydirici)

bilgi = tk.Label(pencere, font=('Arial', 13), bg='#f1f5f9')
bilgi.pack(pady=8)
sonuc = tk.Label(pencere, text='Şut çekmeye hazır!', font=('Arial', 18, 'bold'), bg='#f1f5f9')
sonuc.pack(pady=6)

def hesapla(*args):
    x1, x2, x3 = [a.get() for a in ayarlar]
    z = x1*w1 + x2*w2 + x3*w3 + bias
    sigmoid = 1 / (1 + math.exp(-z))
    bilgi.config(text=f'Z = {z:.2f}    |    Sigmoid skoru: %{sigmoid*100:.1f}')
    return sigmoid

def animasyon(adim, hedef_x, hedef_y, gol):
    oran = adim / 20
    x = 250 + (hedef_x - 250) * oran
    y = 235 + (hedef_y - 235) * oran
    saha.coords(top, x-12, y-12, x+12, y+12)
    if adim < 20:
        pencere.after(20, animasyon, adim+1, hedef_x, hedef_y, gol)
    else:
        sonuc.config(text='GOOOL!' if gol else 'Kaleci kurtardı!', fg='#187443' if gol else '#b42318')
        buton.config(state='normal')
        for a in ayarlar:
            a.config(state='normal')

def sut_cek():
    p = hesapla()
    # Sigmoid skorunu oyun içindeki rastgele gol şansı olarak kullan
    gol = random.random() < p
    buton.config(state='disabled')
    for a in ayarlar:
        a.config(state='disabled')
    sonuc.config(text='Şut çekiliyor...', fg='#334155')
    animasyon(0, 345 if gol else 250, 48 if gol else 75, gol)

buton = tk.Button(pencere, text='ŞUT ÇEK', font=('Arial', 16, 'bold'), command=sut_cek)
buton.pack(pady=(5, 18))
for a in ayarlar:
    a.config(command=hesapla)
hesapla()
pencere.mainloop()
