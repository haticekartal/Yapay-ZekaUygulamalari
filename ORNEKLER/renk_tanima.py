import streamlit as st
import numpy as np
from sklearn.neural_network import MLPClassifier

# 1. Eğitim verileri oluşturma
np.random.seed(42)

X = np.random.randint(0, 256, (1000, 3))

# Baskın RGB kanalına göre etiket oluşturma
y = np.argmax(X, axis=1)

# Verileri 0-1 arasına dönüştürme
X = X / 255

# 2. Yapay sinir ağı oluşturma
model = MLPClassifier(
    hidden_layer_sizes=(8,),
    activation="relu",
    max_iter=2000,
    random_state=42
)

# 3. Modeli eğitme
model.fit(X, y)

# Renk sınıfları
renkler = ["Kırmızı", "Yeşil", "Mavi"]

# 4. Streamlit arayüzü
st.title("🎨 Yapay Zeka Renk Dedektifi")

st.write("RGB değerlerini değiştiriniz.")

r = st.slider("Kırmızı (R)", 0, 255, 230)
g = st.slider("Yeşil (G)", 0, 255, 70)
b = st.slider("Mavi (B)", 0, 255, 100)

# 5. Rengi ekranda gösterme
st.markdown(
    f"""
    <div style="
        background-color: rgb({r},{g},{b});
        height: 180px;
        border-radius: 15px;
    "></div>
    """,
    unsafe_allow_html=True
)

st.write(f"RGB: ({r}, {g}, {b})")

# 6. Kullanıcı verisini hazırlama
giris = np.array([[r, g, b]]) / 255

# 7. Tahmin yapma
tahmin = model.predict(giris)[0]

st.success(f"Yapay Zeka Tahmini: {renkler[tahmin]}")

# 8. Tahmin olasılıkları
olasiliklar = model.predict_proba(giris)[0]

st.subheader("Tahmin Olasılıkları")

for i in range(3):
    st.write(renkler[i])
    st.progress(float(olasiliklar[i]))
    st.write(f"%{olasiliklar[i] * 100:.2f}")