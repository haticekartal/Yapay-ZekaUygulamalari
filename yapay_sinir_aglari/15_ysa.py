"""15 - Iris: KNN, karar ağacı ve MLPClassifier karşılaştırması."""
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score

X, y = load_iris(return_X_y=True)
X_egitim, X_test, y_egitim, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
modeller = {
    "KNN": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=3)),
    "Karar Ağacı": DecisionTreeClassifier(max_depth=3, random_state=42),
    "MLP": make_pipeline(StandardScaler(), MLPClassifier(
        hidden_layer_sizes=(16, 8), max_iter=1000, random_state=42
    )),
}
for isim, model in modeller.items():
    model.fit(X_egitim, y_egitim)
    tahmin = model.predict(X_test)
    print(f"{isim} doğruluk: {accuracy_score(y_test, tahmin):.3f}")
# Tek veri bölmesiyle yapılan kıyas genellenebilir bir üstünlük kanıtı değildir.
