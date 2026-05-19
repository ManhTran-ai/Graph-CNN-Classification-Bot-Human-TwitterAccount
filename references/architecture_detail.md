# Kiến Trúc Chi Tiết: GCN & GAT

## 1. GCN — Graph Convolutional Network

### Công thức toán học
Mỗi GCN layer thực hiện:

```
H^(l+1) = σ( D̃^(-1/2) Ã D̃^(-1/2) H^(l) W^(l) )
```

Trong đó:
- `Ã = A + I` — adjacency matrix + self-loop
- `D̃` — degree matrix của `Ã`
- `H^(l)` — node embeddings ở layer l
- `W^(l)` — learnable weight matrix
- `σ` — activation function (ReLU)

### Ý nghĩa trực quan
> Mỗi node tổng hợp thông tin từ hàng xóm, chia cho bậc (degree) để normalize,
> rồi nhân với weight matrix để học representation mới.

---

## 2. GAT — Graph Attention Network

### Công thức attention
```
e_ij = LeakyReLU( a^T [W h_i || W h_j] )
α_ij = softmax_j(e_ij) = exp(e_ij) / Σ_k exp(e_ik)
h'_i = σ( Σ_j α_ij W h_j )
```

### Multi-head attention
```
h'_i = ||_{k=1}^{K} σ( Σ_j α^k_ij W^k h_j )
```
Với K=8 heads, concat output → dimension tăng 8x.

### Tại sao GAT tốt hơn GCN cho bài này?
- GCN: mọi hàng xóm có trọng số bằng nhau (chỉ normalize theo degree)
- GAT: học được "hàng xóm nào quan trọng hơn" → phù hợp vì bot có pattern follow đặc trưng
- Attention weight có thể visualize → explainability

---

## 3. BERT Text Encoder

### Cách dùng trong project
```python
from transformers import BertTokenizer, BertModel

tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
model = BertModel.from_pretrained('bert-base-uncased')

# Encode tweet text
inputs = tokenizer(text, return_tensors='pt', 
                   truncation=True, max_length=128, padding=True)
with torch.no_grad():
    outputs = model(**inputs)
    
# Lấy [CLS] token (index 0) làm sentence embedding
cls_embedding = outputs.last_hidden_state[:, 0, :]  # shape: [batch, 768]
```

### Tại sao freeze BERT?
- Fine-tuning BERT cần nhiều GPU memory và data
- Với dataset Twitter nhỏ-vừa, frozen BERT đã cho kết quả tốt
- Giúp training nhanh hơn, tránh overfitting

---

## 4. Hybrid Architecture — Chi tiết

```
Input Tweet Text
       │
       ▼
   BERT Encoder (frozen)
       │ [CLS] token
       ▼ (768 dim)
  Linear(768 → 256) + ReLU + Dropout(0.3)
       │
       │ (256 dim)          User Stats (K features)
       │                         │
       │                    Linear(K → 64) + ReLU
       │                         │
       └──────────────┬──────────┘
                      │
                 Concat → (320 dim)
                      │
              Linear(320 → 256) + LayerNorm
                      │
              ┌───────▼────────┐
              │  NODE FEATURE  │  ← Đây là x trong PyG Data
              └───────┬────────┘
                      │
         ┌────────────▼────────────┐
         │     GAT Layer 1         │
         │  GATConv(256, 128,      │
         │    heads=8, concat=True)│
         │  + ELU + Dropout(0.6)   │
         └────────────┬────────────┘
                      │ (1024 dim = 128×8)
         ┌────────────▼────────────┐
         │     GAT Layer 2         │
         │  GATConv(1024, 64,      │
         │    heads=1, concat=False)│
         │  + ELU                  │
         └────────────┬────────────┘
                      │ (64 dim)
              Linear(64 → 2) + LogSoftmax
                      │
               [0: Human/Real]
               [1: Bot/Fake]
```

---

## 5. Graph Construction từ Twitter Data

### Các loại edge có thể tạo:

| Edge Type | Source | Destination | Ý nghĩa |
|-----------|--------|-------------|---------|
| Follow | follower_user_id | followed_user_id | A follow B |
| Retweet | retweeter_id | original_author_id | A retweet bài của B |
| Reply | replier_id | replied_to_id | A reply bình luận B |
| Mention | mentioner_id | mentioned_id | A mention @B |
| Co-hashtag | user_A | user_B | Cùng dùng hashtag X |

### Undirected vs Directed:
- Dùng **undirected** (thêm reverse edges) cho GCN/GAT cơ bản
- `edge_index = torch.cat([edges, edges.flip(0)], dim=1)`

### Xử lý isolated nodes:
- Nodes không có edge vẫn giữ lại (dùng self-loop)
- `add_self_loops=True` trong GATConv là mặc định

---

## 6. Transductive vs Inductive Learning

**Project này dùng Transductive Learning:**
- Toàn bộ graph (kể cả test nodes) được đưa vào model
- Chỉ **mask** labels của test nodes khi tính loss
- Model thấy được structure của test nodes → accuracy cao hơn

```python
# Chỉ tính loss trên train nodes
loss = criterion(out[data.train_mask], data.y[data.train_mask])

# Evaluate trên test nodes
pred = out[data.test_mask].argmax(dim=1)
correct = pred == data.y[data.test_mask]
```
