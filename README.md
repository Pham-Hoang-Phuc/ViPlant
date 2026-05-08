# ViPlant 🌿 — Hệ thống Chẩn đoán Bệnh Lá Sầu Riêng

Hệ thống RAG (Retrieval-Augmented Generation) hỗ trợ chẩn đoán 5 loại bệnh trên lá sầu riêng bằng cách kết hợp kết quả từ mô hình YOLO với cơ sở tri thức lưu trong Milvus Vector Database.

---

## Cấu trúc dự án

```
.
├── docker-compose.yaml       ← All-in-one: khởi động toàn bộ hệ thống
├── requirements.txt          ← Python dependencies
├── .env.example              ← Template biến môi trường
│
├── docker/
│   ├── Dockerfile            ← Image cho Python app container
│   └── volumes/              ← Data persistence (tự tạo, không commit git)
│       ├── etcd/
│       ├── minio/
│       └── milvus/
│
├── src/                      ← Source code
│   ├── ingest.py             ← Nạp dữ liệu .md vào Milvus
│   ├── search.py             ← Truy vấn Milvus theo Class ID
│   └── main.py               ← File all-in-one (ingest + search)
│
└── data/                     ← Tài liệu bệnh (Markdown)
    ├── Phomopsis.md          ← Class 0: Phomopsis durionis
    ├── Rhizoctonia.md        ← Class 1: Rhizoctonia solani
    ├── blight.md             ← Class 2: Leaf Blight
    ├── Colletotrichum.md     ← Class 3: Colletotrichum
    └── Algal.md              ← Class 4: Algal Leaf Spot
```

---

## Quick Start

### 1. Clone & Cấu hình

```bash
git clone <repo-url>
cd <repo-dir>

# Tạo file .env từ template và điền API key
cp .env.example .env
# Mở .env và điền: GEMINI_API_KEY=<your_key>
```

### 2. Khởi động tất cả services

```bash
docker compose up -d --build
```

Lệnh này sẽ khởi động:
| Container | Mô tả | Port |
|---|---|---|
| `viplant-etcd` | Key-value store cho Milvus | — |
| `viplant-minio` | Object storage cho Milvus | 9000, 9001 |
| `viplant-milvus` | Vector Database | **19530** |
| `viplant-attu` | Milvus Web UI | **8000** |
| `viplant-app` | Python app container | — |

> Lần đầu chạy cần **1-2 phút** để Milvus khởi động và pass health check trước khi `viplant-app` start.

### 3. Kiểm tra trạng thái

```bash
docker compose ps
```

Tất cả services phải ở trạng thái `running (healthy)`.

### 4. Nạp dữ liệu vào Milvus (lần đầu)

```bash
docker exec -it viplant-app python src/ingest.py
```

Script sẽ đọc 5 file `.md` trong `data/`, tạo embedding bằng Gemini, và nạp vào Milvus collection `durian_diseases`.

### 5. Test truy vấn

```bash
docker exec -it viplant-app python src/search.py
```

## Truy cập Attu (Milvus GUI)

Mở trình duyệt: **http://172.22.0.5:3000**

- Nếu không được hãy bấm vào container zilliz/attu, bấm viewlog sẽ thấy được đường dẫn

Kết nối với: `milvus:19530` (từ trong Attu UI)

---

## Biến môi trường (`.env`)

| Biến | Mô tả | Bắt buộc |
|---|---|---|
| `GEMINI_API_KEY` | Google Gemini API key để tạo embedding | ✅ |

Lấy key tại: https://aistudio.google.com/app/apikey
