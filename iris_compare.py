"""Phân loại hoa Iris: so sánh k-NN và MLP bằng scikit-learn."""
from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# 1. Đọc dữ liệu: 4 đặc trưng, 3 loài hoa
df = pd.read_csv(Path(__file__).parent / "data" / "iris.csv")
X = df.iloc[:, :4].to_numpy()
y = df["nhan"].to_numpy()
ten_loai = df.drop_duplicates("nhan").sort_values("nhan")["ten_loai"].tolist()

# 2. Chia train/test (70/30), giữ nguyên tỉ lệ các lớp
X_tr, X_te, y_tr, y_te = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y)

# 3. Hai mô hình, đều chuẩn hóa đặc trưng trước khi học
models = {
    "k-NN (k=5)": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5)),
    "MLP (16,16)": make_pipeline(
        StandardScaler(),
        MLPClassifier(hidden_layer_sizes=(16, 16), max_iter=2000, random_state=42)),
}

# 4. Huấn luyện và đánh giá
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
for name, model in models.items():
    model.fit(X_tr, y_tr)
    pred = model.predict(X_te)
    scores = cross_val_score(model, X, y, cv=cv)
    print(f"===== {name} =====")
    print(f"Accuracy tập kiểm tra: {accuracy_score(y_te, pred):.3f}")
    print(f"Accuracy 5-fold CV:    {scores.mean():.3f} ± {scores.std():.3f}")
    print(classification_report(y_te, pred, target_names=ten_loai, digits=3))
