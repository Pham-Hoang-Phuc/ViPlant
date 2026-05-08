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
# 1. KHỞI TẠO EMBEDDING MODEL (Google Gemini - google-genai SDK)
# =============================================================================
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
if not GEMINI_API_KEY:
    raise EnvironmentError("Không tìm thấy GEMINI_API_KEY trong file .env")

# Khởi tạo client google-genai (thay thế google-generativeai đã deprecated)
genai_client = genai.Client(api_key=GEMINI_API_KEY)

EMBEDDING_MODEL = "gemini-embedding-2"
EMBEDDING_DIM = 3072  # gemini-embedding-2 trả về 3072 chiều


def embed_documents(texts: List[str]) -> List[List[float]]:
    """Embedding danh sách văn bản (dùng khi nạp vào DB).
    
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


def embed_query(text: str) -> List[float]:
    """Embedding 1 câu truy vấn (dùng khi tìm kiếm)."""
    result = genai_client.models.embed_content(
        model=EMBEDDING_MODEL,
        contents=text,
        config={
            "task_type": "RETRIEVAL_QUERY",
        },
    )
    return result.embeddings[0].values


print("Đang khởi tạo Gemini Embedding model...")
# Kiểm tra nhanh embedding hoạt động
_test_vec = embed_query("test")
print(f"Gemini Embedding model đã sẵn sàng (dim={len(_test_vec)}).\n")

# =============================================================================
# 2. CẤU HÌNH MARKDOWN SPLITTER
# =============================================================================
# Định nghĩa các heading dùng để phân tách chunk
headers_to_split_on = [
    ("#", "DiseaseName"),
    ("##", "Section"),
    ("###", "SubSection"),
]

# strip_headers=False → giữ lại nội dung heading trong page_content
# Điều này giúp LLM hiểu ngữ nghĩa của từng chunk tốt hơn
markdown_splitter = MarkdownHeaderTextSplitter(
    headers_to_split_on=headers_to_split_on,
    strip_headers=False,
)

# =============================================================================
# 3. ĐỌC VÀ XỬ LÝ CÁC FILE BỆNH
# =============================================================================
# Đường dẫn tới thư mục chứa dữ liệu (tương đối so với vị trí file này)
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, "..", "data"))

# Danh sách 5 loại bệnh khớp với Class ID của YOLO model
disease_files = [
    {"path": "Phomopsis.md",     "class_id": 0, "disease": "Phomopsis durionis"},
    {"path": "Rhizoctonia.md",   "class_id": 1, "disease": "Rhizoctonia solani"},
    {"path": "blight.md",        "class_id": 2, "disease": "Leaf Blight"},
    {"path": "Colletotrichum.md","class_id": 3, "disease": "Colletotrichum"},
    {"path": "Algal.md",         "class_id": 4, "disease": "Algal Leaf Spot"},
]

all_docs = []

print("Đang đọc và phân tách các file bệnh...")
for item in disease_files:
    file_path = os.path.join(DATA_DIR, item["path"])

    if not os.path.exists(file_path):
        print(f"Không tìm thấy file: {file_path} → Bỏ qua.")
        continue

    with open(file_path, "r", encoding="utf-8") as f:
        content = f.read()

    chunks = markdown_splitter.split_text(content)

    for chunk in chunks:
        # Gán metadata để hỗ trợ filtering theo Class ID sau này
        chunk.metadata["class_id"] = item["class_id"]
        chunk.metadata["disease_name"] = item["disease"]
        chunk.metadata["source_file"] = item["path"]
        all_docs.append(chunk)

    print(f"[{item['class_id']}] {item['disease']}: {len(chunks)} chunks")

print(f"\nTổng số chunks: {len(all_docs)}\n")

if not all_docs:
    raise RuntimeError("Không có tài liệu nào để nạp. Kiểm tra lại thư mục datas/.")

# =============================================================================
# 4. ĐẨY DỮ LIỆU LÊN MILVUS (sử dụng pymilvus)
# =============================================================================
MILVUS_HOST = os.getenv("MILVUS_HOST", "127.0.0.1")
MILVUS_PORT = os.getenv("MILVUS_PORT", "19530")
COLLECTION_NAME = "durian_diseases"

# --- 4.1 Kết nối Milvus ---
print(f"Đang kết nối tới Milvus ({MILVUS_HOST}:{MILVUS_PORT})...")
connections.connect(alias="default", host=MILVUS_HOST, port=MILVUS_PORT)
print("Đã kết nối Milvus thành công.\n")

# --- 4.2 Xóa collection cũ nếu tồn tại (drop_old) ---
if utility.has_collection(COLLECTION_NAME):
    print(f"Collection '{COLLECTION_NAME}' đã tồn tại → Xóa để tạo mới.")
    utility.drop_collection(COLLECTION_NAME)

# --- 4.3 Định nghĩa schema collection ---
fields = [
    FieldSchema(name="id", dtype=DataType.INT64, is_primary=True, auto_id=True),
    FieldSchema(name="text", dtype=DataType.VARCHAR, max_length=65535,
                description="Nội dung chunk văn bản"),
    FieldSchema(name="vector", dtype=DataType.FLOAT_VECTOR, dim=EMBEDDING_DIM,
                description="Embedding vector"),
    FieldSchema(name="class_id", dtype=DataType.INT64,
                description="Class ID bệnh từ YOLO (0-4)"),
    FieldSchema(name="disease_name", dtype=DataType.VARCHAR, max_length=256,
                description="Tên bệnh"),
    FieldSchema(name="source_file", dtype=DataType.VARCHAR, max_length=256,
                description="Tên file nguồn"),
    FieldSchema(name="disease_heading", dtype=DataType.VARCHAR, max_length=512,
                description="Heading tên bệnh (từ # trong markdown)"),
    FieldSchema(name="section", dtype=DataType.VARCHAR, max_length=512,
                description="Section (từ ## trong markdown)"),
    FieldSchema(name="sub_section", dtype=DataType.VARCHAR, max_length=512,
                description="Sub-section (từ ### trong markdown)"),
]

schema = CollectionSchema(
    fields=fields,
    description="Vector DB cho hệ thống chẩn đoán bệnh lá sầu riêng ViPlant",
    enable_dynamic_field=False,
)

collection = Collection(name=COLLECTION_NAME, schema=schema)
print(f"Đã tạo collection '{COLLECTION_NAME}' thành công.\n")

# --- 4.4 Chuẩn bị dữ liệu và embedding ---
print("Đang tạo embedding cho các chunks...")

# Chia batch để tránh vượt quota API (mỗi batch tối đa 20 texts)
BATCH_SIZE = 20
texts_all = [doc.page_content for doc in all_docs]
vectors_all = []

for i in range(0, len(texts_all), BATCH_SIZE):
    batch = texts_all[i : i + BATCH_SIZE]
    batch_vectors = embed_documents(batch)
    vectors_all.extend(batch_vectors)
    print(f"  Embedded batch {i // BATCH_SIZE + 1}/{(len(texts_all) - 1) // BATCH_SIZE + 1} "
          f"({len(batch)} texts)")
    # Thêm delay nhỏ để tránh rate limit
    if i + BATCH_SIZE < len(texts_all):
        time.sleep(0.5)

print(f"Đã tạo embedding xong: {len(vectors_all)} vectors.\n")

# --- 4.5 Chuẩn bị dữ liệu insert ---
insert_data = [
    # text
    [doc.page_content for doc in all_docs],
    # vector
    vectors_all,
    # class_id
    [doc.metadata["class_id"] for doc in all_docs],
    # disease_name
    [doc.metadata["disease_name"] for doc in all_docs],
    # source_file
    [doc.metadata["source_file"] for doc in all_docs],
    # disease_heading (từ metadata DiseaseName của markdown splitter)
    [doc.metadata.get("DiseaseName", "") for doc in all_docs],
    # section
    [doc.metadata.get("Section", "") for doc in all_docs],
    # sub_section
    [doc.metadata.get("SubSection", "") for doc in all_docs],
]

# --- 4.6 Insert dữ liệu ---
print("Đang nạp dữ liệu vào Milvus...")
insert_result = collection.insert(insert_data)
collection.flush()
print(f"Đã nạp {insert_result.insert_count} records vào Milvus thành công!\n")

# --- 4.7 Tạo index cho vector field ---
print("Đang tạo index cho vector field...")
index_params = {
    "metric_type": "COSINE",      # Cosine similarity phù hợp cho text embedding
    "index_type": "IVF_FLAT",     # Index phù hợp cho dataset nhỏ-trung bình
    "params": {"nlist": 128},
}
collection.create_index(field_name="vector", index_params=index_params)
print("Đã tạo index thành công.\n")

# Load collection vào memory để search
collection.load()
print("Collection đã được load vào memory, sẵn sàng truy vấn.\n")


# =============================================================================
# 5. HÀM TRUY VẤN
# =============================================================================
def search_disease_info(query: str, yolo_class_id: int, top_k: int = 3) -> list:
    """
    Tìm kiếm thông tin bệnh dựa trên câu hỏi và Class ID từ YOLO.

    Args:
        query:         Câu hỏi / mô tả triệu chứng từ người dùng hoặc hệ thống.
        yolo_class_id: Class ID từ mô hình YOLO (0-4).
        top_k:         Số lượng kết quả trả về.

    Returns:
        Danh sách dict chứa text, metadata, và score.
    """
    # Embedding câu query
    query_vector = embed_query(query)

    # Thiết lập search params
    search_params = {
        "metric_type": "COSINE",
        "params": {"nprobe": 16},
    }

    # Thực hiện search với filter theo class_id
    results = collection.search(
        data=[query_vector],
        anns_field="vector",
        param=search_params,
        limit=top_k,
        expr=f"class_id == {yolo_class_id}",
        output_fields=["text", "class_id", "disease_name", "source_file",
                        "disease_heading", "section", "sub_section"],
    )

    # Parse kết quả
    parsed_results = []
    for hits in results:
        for hit in hits:
            parsed_results.append({
                "id": hit.id,
                "score": hit.score,
                "text": hit.entity.get("text"),
                "class_id": hit.entity.get("class_id"),
                "disease_name": hit.entity.get("disease_name"),
                "source_file": hit.entity.get("source_file"),
                "disease_heading": hit.entity.get("disease_heading"),
                "section": hit.entity.get("section"),
                "sub_section": hit.entity.get("sub_section"),
            })

    return parsed_results


# =============================================================================
# 6. DEMO TRUY VẤN
# =============================================================================
if __name__ == "__main__":
    print("=" * 60)
    print("DEMO TRUY VẤN RAG")
    print("=" * 60)

    # Ví dụ: YOLO phát hiện bệnh Phomopsis (Class ID = 0)
    test_query = "Triệu chứng đốm mắt cua trên lá sầu riêng là gì?"
    test_class_id = 0

    print(f"Câu hỏi : {test_query}")
    print(f"Class ID : {test_class_id} (Phomopsis durionis)")
    print("-" * 60)

    context_results = search_disease_info(test_query, test_class_id)

    for i, res in enumerate(context_results, 1):
        section = res.get("section") or res.get("disease_heading") or "N/A"
        print(f"\n[{i}] Section  : {section}")
        print(f"    Score    : {res['score']:.4f}")
        print(f"    Bệnh     : {res['disease_name']}")
        print(f"    Nội dung : {res['text'][:200]}...")