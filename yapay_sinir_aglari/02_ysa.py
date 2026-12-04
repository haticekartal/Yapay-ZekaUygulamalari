"""02 - Tek nöronda eşik (step) aktivasyonu."""
def esik_fonksiyonu(deger):
    return 1 if deger >= 0 else 0

def noron(x1, x2):
    w1, w2, bias = 0.8, 0.6, -2.0
    toplam = x1 * w1 + x2 * w2 + bias
    return toplam, esik_fonksiyonu(toplam)

for saat, tekrar in [(1, 0), (2, 1), (3, 2)]:
    toplam, sonuc = noron(saat, tekrar)
    print(f"Çalışma={saat}, tekrar={tekrar} => z={toplam:.2f}, çıktı={sonuc}")
# 1 = örnek eşik sağlandı; 0 = sağlanmadı. Bu, gerçek not tahmin modeli değildir.
