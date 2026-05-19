# Graph CNN Bot Detection

## Môn học: Machine Learning

## Chủ đề: Phát hiện Bot/Tài khoản giả trên Twitter sử dụng Graph Convolutional Neural Networks (GCN) + Graph Attention Networks (GAT) + BERT

---

## Cấu trúc Project

```
graph-bot-detection/
├── data/
│   ├── raw/                    # Raw data từ Kaggle
│   ├── processed/              # Sau khi clean & process (embeddings cached)
│   └── graph/                  # Saved PyG graph objects (.pt files)
│
├── src/
│   ├── data/
│   │   ├── downloader.py       # Kaggle API download
│   │   ├── preprocessor.py     # Clean, EDA, feature engineering
│   │   └── graph_builder.py    # Xây dựng PyG graph object
│   │
│   ├── models/
│   │   ├── text_encoder.py     # BERT wrapper (frozen)
│   │   ├── gcn_model.py        # GCN baseline
│   │   └── gat_model.py        # Hybrid GAT model
│   │
│   ├── training/
│   │   ├── trainer.py          # Training loop + early stopping
│   │   └── evaluator.py        # Metrics & evaluation
│   │
│   └── visualization/
│       ├── graph_viz.py        # EDA, training curves, t-SNE
│       └── attention_viz.py    # GAT attention heatmap & subgraph
│
├── notebooks/
│   └── kaggle_training.ipynb   # NOTEBOOK ĐỂ TRAIN TRÊN KAGGLE
│
├── configs/
│   └── config.yaml             # Hyperparameters
│
├── main_config.yaml            # Main configuration
├── main.py                     # Entry point (full pipeline)
├── requirements.txt            # Python dependencies
└── README.md                   # This file
```

---

## Hướng dẫn sử dụng

### Cách 1: Chạy toàn bộ pipeline bằng `main.py`

```bash
# Cài đặt dependencies
pip install -r requirements.txt

# Chạy pipeline đầy đủ
python main.py --config main_config.yaml

# Hoặc chạy với options cụ thể
python main.py --dataset "m迟到pkaggle/twitter-user-propaganda-detection" --epochs 200
```

### Cách 2: Train trên Kaggle Notebook

1. Mở `notebooks/kaggle_training.ipynb` trên Kaggle
2. Upload file notebook lên Kaggle
3. Upload dataset (users.csv, edges.csv) lên Kaggle
4. Cập nhật `DATA_PATH` trong Cell 2
5. Run từng cell từ 1 đến 11

---

## Kiến trúc Model

### Hybrid GAT (Model chính)

```
Input Tweet Text                    User Stats (K features)
      │                                    │
      ▼                                    ▼
  BERT Encoder (frozen)            Linear(K → 64) + ReLU
      │ [768 dim]                            │
      ▼                                      │
Linear(768 → 256) + ReLU                Concat → (320 dim)
      │                                     │
      └────────────────┬────────────────────┘
                       │
              Linear(320 → 256) + LayerNorm
                       │
               ┌───────▼────────┐
               │  GAT Layer 1  │
               │  (8 heads,     │
               │   concat=True) │
               │  + ELU + Drop  │
               └───────┬────────┘
                       │ (1024 dim)
               ┌───────▼────────┐
               │  GAT Layer 2  │
               │  (1 head,     │
               │   concat=False│
               │  + ELU        │
               └───────┬────────┘
                       │ (64 dim)
               Linear(64 → 2) + LogSoftmax
                       │
                [0: Human, 1: Bot]
```

### GCN Baseline

```
Input Features → GCNConv(256) → ReLU → Dropout(0.5)
                        ↓
              GCNConv(128) → ReLU
                        ↓
               Linear(128 → 2) + LogSoftmax
```

---

## Pipeline thực hiện

1. **Download Dataset** từ Kaggle
2. **EDA & Visualization** - phân tích dữ liệu
3. **Feature Engineering** - làm sạch text + rút trích user stats
4. **BERT Encoding** - mã hóa text thành vector 768 chiều
5. **Graph Construction** - xây đồ thị từ user relationships
6. **Model Training** - train GCN baseline + Hybrid GAT
7. **Evaluation** - so sánh metrics (F1, AUC-ROC, Precision, Recall)
8. **Ablation Study** - chứng minh hybrid model vượt trội
9. **Visualization** - t-SNE, attention heatmap, confusion matrix

---

## Metrics đánh giá

| Metric | Mô tả | Tầm quan trọng |
|--------|--------|----------------|
| F1 (Macro) | Trung bình điều hòa precision/recall | **Quan trọng nhất** |
| AUC-ROC | Khả năng phân biệt independent của threshold | Rất quan trọng |
| Precision | Độ chính xác khi dự đoán Bot | Quan trọng |
| Recall | Khả năng phát hiện Bot thật | Quan trọng |
| Accuracy | Tổng thể độ chính xác | Tham khảo |

---

## Yêu cầu hệ thống

- Python 3.8+
- GPU với CUDA support (khuyến nghị cho BERT encoding)
- RAM: 16GB+
- Disk: 10GB+ (cho dataset và model checkpoints)

## Cài đặt Dependencies

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
pip install torch-geometric torch-scatter torch-sparse torch-cluster torch-spline-conv -f https://data.pyg.org/whl/torch-2.0.0+cu118.html
pip install transformers datasets pandas numpy scikit-learn matplotlib seaborn networkx tqdm pyyaml kaggle
```
