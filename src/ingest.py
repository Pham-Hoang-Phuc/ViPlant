"""
ingest.py — Nạp dữ liệu bệnh sầu riêng vào Milvus Vector Database
==================================================================
Quy trình:
  1. Đọc các file .md từ thư mục datas/
  2. Phân tách thành chunks theo heading Markdown
  3. Tạo embedding bằng Gemini gemini-embedding-2
  4. Tạo schema + nạp dữ liệu vào collection Milvus

Chạy: python ingest.py
"""

import os
import time
from typing import List

from dotenv import load_dotenv
from google import genai
from langchain_text_splitters import MarkdownHeaderTextSplitter
from pymilvus import (
    connections,
    Collection,
    CollectionSchema,
    FieldSchema,
    DataType,
    utility,
)

# Tải biến môi trường từ file .env
load_dotenv()

# =============================================================================
# 1. CẤU HÌNH CHUNG
# =============================================================================
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
if not GEMINI_API_KEY:
    raise EnvironmentError("Không tìm thấy GEMINI_API_KEY trong file .env")

EMBEDDING_MODEL = "gemini-embedding-2"
EMBEDDING_DIM   = 3072   # gemini-embedding-2 trả về 3072 chiều
BATCH_SIZE      = 20     # Số texts tối đa mỗi lần gọi API embedding

MILVUS_HOST      = os.getenv("MILVUS_HOST", "127.0.0.1")
MILVUS_PORT      = os.getenv("MILVUS_PORT", "19530")
COLLECTION_NAME  = "durian_diseases"

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, "..", "data"))

# Danh sách 5 loại bệnh khớp với Class ID của YOLO model
DISEASE_FILES = [
    {"path": "Phomopsis.md",      "class_id": 0, "disease": "Phomopsis durionis"},
    {"path": "Rhizoctonia.md",    "class_id": 1, "disease": "Rhizoctonia solani"},
    {"path": "blight.md",         "class_id": 2, "disease": "Leaf Blight"},
    {"path": "Colletotrichum.md", "class_id": 3, "disease": "Colletotrichum"},
    {"path": "Algal.md",          "class_id": 4, "disease": "Algal Leaf Spot"},
]

# =============================================================================
# 2. KHỞI TẠO EMBEDDING CLIENT
# =============================================================================
genai_client = genai.Client(api_key=GEMINI_API_KEY)


def embed_documents(texts: List[str]) -> List[List[float]]:
    """Embedding danh sách văn bản (task: RETRIEVAL_DOCUMENT).
    
    Lưu ý: google-genai SDK chỉ trả về 1 embedding khi truyền list,
    nên phải gọi từng text một để đảm bảo trả về đúng N embeddings.
    """
    vectors = []
    for text in texts:
        result = genai_client.models.embed_content(
            model=EMBEDDING_MODEL,
            contents=text,
            config={"task_type": "RETRIEVAL_DOCUMENT"},
        )
        vectors.append(result.embeddings[0].values)
    return vectors


# =============================================================================
# 3. ĐỌC VÀ PHÂN TÁCH CÁC FILE BỆNH
# =============================================================================
def load_documents() -> list:
    """Đọc tất cả file .md và phân tách thành chunks có metadata."""
    headers_to_split_on = [
        ("#",   "DiseaseName"),
        ("##",  "Section"),
        ("###", "SubSection"),
    ]
    splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=headers_to_split_on,
        strip_headers=False,  # Giữ heading trong page_content → LLM hiểu context tốt hơn
    )

    all_docs = []
    print("Đang đọc và phân tách các file bệnh...")
    for item in DISEASE_FILES:
        file_path = os.path.join(DATA_DIR, item["path"])
        if not os.path.exists(file_path):
            print(f"  [WARN] Không tìm thấy: {file_path} → Bỏ qua.")
            continue

        with open(file_path, "r", encoding="utf-8") as f:
            content = f.read()

        chunks = splitter.split_text(content)
        for chunk in chunks:
            chunk.metadata["class_id"]    = item["class_id"]
            chunk.metadata["disease_name"] = item["disease"]
            chunk.metadata["source_file"]  = item["path"]
            all_docs.append(chunk)

        print(f"  [{item['class_id']}] {item['disease']}: {len(chunks)} chunks")

    print(f"\nTổng số chunks: {len(all_docs)}\n")
    return all_docs


# =============================================================================
# 4. TẠO COLLECTION MILVUS
# =============================================================================
def create_collection() -> Collection:
    """Xóa collection cũ (nếu có) và tạo mới với schema chuẩn."""
    if utility.has_collection(COLLECTION_NAME):
        print(f"Collection '{COLLECTION_NAME}' đã tồn tại → Xóa để tạo mới.")
        utility.drop_collection(COLLECTION_NAME)

    fields = [
        FieldSchema(name="id",              dtype=DataType.INT64,         is_primary=True, auto_id=True),
        FieldSchema(name="text",            dtype=DataType.VARCHAR,        max_length=65535,
                    description="Nội dung chunk văn bản"),
        FieldSchema(name="vector",          dtype=DataType.FLOAT_VECTOR,   dim=EMBEDDING_DIM,
                    description="Embedding vector"),
        FieldSchema(name="class_id",        dtype=DataType.INT64,
                    description="Class ID bệnh từ YOLO (0-4)"),
        FieldSchema(name="disease_name",    dtype=DataType.VARCHAR,        max_length=256,
                    description="Tên bệnh"),
        FieldSchema(name="source_file",     dtype=DataType.VARCHAR,        max_length=256,
                    description="Tên file nguồn"),
        FieldSchema(name="disease_heading", dtype=DataType.VARCHAR,        max_length=512,
                    description="Heading # trong markdown"),
        FieldSchema(name="section",         dtype=DataType.VARCHAR,        max_length=512,
                    description="Heading ## trong markdown"),
        FieldSchema(name="sub_section",     dtype=DataType.VARCHAR,        max_length=512,
                    description="Heading ### trong markdown"),
    ]

    schema = CollectionSchema(
        fields=fields,
        description="Vector DB cho hệ thống chẩn đoán bệnh lá sầu riêng ViPlant",
        enable_dynamic_field=False,
    )

    collection = Collection(name=COLLECTION_NAME, schema=schema)
    print(f"Đã tạo collection '{COLLECTION_NAME}' thành công.\n")
    return collection


# =============================================================================
# 5. PIPELINE CHÍNH
# =============================================================================
def main():
    # Kiểm tra embedding model
    print("Đang kiểm tra Gemini Embedding model...")
    _test = embed_documents(["test"])
    print(f"Embedding model sẵn sàng (dim={len(_test[0])}).\n")

    # Bước 1: Đọc & phân tách dữ liệu
    all_docs = load_documents()
    if not all_docs:
        raise RuntimeError("Không có tài liệu nào để nạp. Kiểm tra lại thư mục datas/.")

    # Bước 2: Kết nối Milvus
    print(f"Đang kết nối tới Milvus ({MILVUS_HOST}:{MILVUS_PORT})...")
    connections.connect(alias="default", host=MILVUS_HOST, port=MILVUS_PORT)
    print("Đã kết nối Milvus thành công.\n")

    # Bước 3: Tạo collection
    collection = create_collection()

    # Bước 4: Tạo embedding theo batch
    print("Đang tạo embedding cho các chunks...")
    texts_all   = [doc.page_content for doc in all_docs]
    vectors_all = []
    total_batches = (len(texts_all) - 1) // BATCH_SIZE + 1

    for i in range(0, len(texts_all), BATCH_SIZE):
        batch         = texts_all[i : i + BATCH_SIZE]
        batch_vectors = embed_documents(batch)
        vectors_all.extend(batch_vectors)
        print(f"  Batch {i // BATCH_SIZE + 1}/{total_batches} — {len(batch)} texts")
        if i + BATCH_SIZE < len(texts_all):
            time.sleep(0.5)  # Tránh rate limit

    print(f"Đã tạo embedding xong: {len(vectors_all)} vectors.\n")

    # Bước 5: Insert dữ liệu
    insert_data = [
        [doc.page_content                       for doc in all_docs],   # text
        vectors_all,                                                      # vector
        [doc.metadata["class_id"]               for doc in all_docs],   # class_id
        [doc.metadata["disease_name"]           for doc in all_docs],   # disease_name
        [doc.metadata["source_file"]            for doc in all_docs],   # source_file
        [doc.metadata.get("DiseaseName", "")    for doc in all_docs],   # disease_heading
        [doc.metadata.get("Section",     "")    for doc in all_docs],   # section
        [doc.metadata.get("SubSection",  "")    for doc in all_docs],   # sub_section
    ]

    print("Đang nạp dữ liệu vào Milvus...")
    result = collection.insert(insert_data)
    collection.flush()
    print(f"Đã nạp {result.insert_count} records thành công!\n")

    # Bước 6: Tạo index
    print("Đang tạo index cho vector field...")
    index_params = {
        "metric_type": "COSINE",   # Cosine similarity phù hợp cho text embedding
        "index_type":  "IVF_FLAT", # Phù hợp cho dataset nhỏ-trung bình
        "params":      {"nlist": 128},
    }
    collection.create_index(field_name="vector", index_params=index_params)
    print("Đã tạo index thành công.\n")

    print("=" * 50)
    print("HOÀN TẤT — Dữ liệu đã sẵn sàng để truy vấn.")
    print(f"  Collection : {COLLECTION_NAME}")
    print(f"  Records    : {result.insert_count}")
    print(f"  Dimension  : {EMBEDDING_DIM}")
    print("=" * 50)


if __name__ == "__main__":
    main()
