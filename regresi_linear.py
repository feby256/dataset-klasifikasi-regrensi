import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# load dataset iris
data = pd.read_csv("Iris.csv")

# fitur (X) dan target (y)
X = data[["SepalLengthCm", "SepalWidthCm", "PetalWidthCm"]]
y = data["PetalLengthCm"]

# split data (80% train, 20% test)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# model regresi linear berganda
model = LinearRegression()
model.fit(X_train, y_train)

# prediksi data uji
y_pred = model.predict(X_test)

# evaluasi model
print("MSE:", mean_squared_error(y_test, y_pred))
print("R2 Score:", r2_score(y_test, y_pred))

# contoh prediksi data baru
data_baru = [[5.1, 3.5, 0.2]]  # SepalLength, SepalWidth, PetalWidth
hasil = model.predict(data_baru)

print("Prediksi Petal Length:", hasil)
