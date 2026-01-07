import pandas as pd
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# cek file csv
files = os.listdir()
csv_files = [f for f in files if f.endswith(".csv")]

if len(csv_files) == 0:
    raise FileNotFoundError("File CSV tidak ditemukan")

filename = csv_files[0]
print("Dataset:", filename)

# load dataset
data = pd.read_csv(filename)

# hapus kolom Id jika ada
if "Id" in data.columns:
    data = data.drop(columns=["Id"])

# fitur dan label
X = data.drop(columns=["Species"])
y = data["Species"]

# split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# normalisasi
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# model KNN
model = KNeighborsClassifier(n_neighbors=5)
model.fit(X_train, y_train)

# prediksi
y_pred = model.predict(X_test)

# evaluasi
print("Akurasi:", accuracy_score(y_test, y_pred))
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))
print("Classification Report:")
print(classification_report(y_test, y_pred))

# contoh input data baru
data_baru = [[5.1, 3.5, 1.4, 0.2]]
data_baru = scaler.transform(data_baru)
hasil = model.predict(data_baru)

print("Prediksi data baru:", hasil)
