# Phân loại hoa Iris: k-NN vs MLP

Demo dùng scikit-learn để phân loại 3 loài hoa Iris (setosa, versicolor, virginica) và so sánh độ chính xác của k-NN và MLP.

## Cách chạy

```bash
pip install -r requirements.txt
python iris_compare.py
```

## Thiết lập

- Dữ liệu: `data/iris.csv`, 150 mẫu, 4 đặc trưng
- Chia 70% train, 30% test (`stratify`, `random_state=42`)
- Chuẩn hóa bằng `StandardScaler` (chỉ fit trên dữ liệu huấn luyện)
- k-NN: `k=5`. MLP: 2 lớp ẩn (16, 16), `max_iter=2000`

## Kết quả

| Mô hình | Accuracy tập kiểm tra | Accuracy 5-fold CV |
|---|---|---|
| k-NN (k=5) | 0.911 | 0.973 ± 0.025 |
| MLP (16,16) | 0.911 | 0.953 ± 0.045 |

(Chạy với scikit-learn 1.9.1; phiên bản khác có thể lệch nhẹ.)

## Nhận xét

- Trên tập kiểm tra, hai mô hình bằng nhau: đều đúng 41/45 mẫu.
- Cả hai nhận đúng toàn bộ setosa; lỗi chỉ nằm giữa versicolor và virginica.
- Trong 5-fold CV, k-NN nhỉnh hơn một chút, nhưng chênh lệch nhỏ so với độ lệch chuẩn nên chưa thể kết luận mô hình nào tốt hơn.
- Với dữ liệu nhỏ như Iris, k-NN đơn giản là đã đủ tốt.
