"""
search.py — Truy vấn dữ liệu bệnh sầu riêng từ Milvus Vector Database
=======================================================================
Yêu cầu: collection 'durian_diseases' đã được nạp bởi ingest.py

Chạy: python search.py
"""

import os
from typing import List

from dotenv import load_dotenv
from google import genai
from pymilvus import connections, Collection

# Tải biến môi trường từ file .env
load_dotenv()

# =============================================================================
# 1. CẤU HÌNH CHUNG
# =============================================================================
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
if not GEMINI_API_KEY:
    raise EnvironmentError("Không tìm thấy GEMINI_API_KEY trong file .env")

EMBEDDING_MODEL = "gemini-embedding-2"

MILVUS_HOST     = os.getenv("MILVUS_HOST", "127.0.0.1")
MILVUS_PORT     = os.getenv("MILVUS_PORT", "19530")
COLLECTION_NAME = "durian_diseases"

# Map Class ID → tên bệnh (dùng để hiển thị)
CLASS_ID_MAP = {
    0: "Phomopsis durionis",
    1: "Rhizoctonia solani",
    2: "Leaf Blight",
    3: "Colletotrichum",
    4: "Algal Leaf Spot",
}

# =============================================================================
# 2. KHỞI TẠO EMBEDDING CLIENT
# =============================================================================
genai_client = genai.Client(api_key=GEMINI_API_KEY)


def embed_query(text: str) -> List[float]:
    """Embedding 1 câu truy vấn (task: RETRIEVAL_QUERY)."""
    result = genai_client.models.embed_content(
        model=EMBEDDING_MODEL,
        contents=text,
        config={"task_type": "RETRIEVAL_QUERY"},
    )
    return result.embeddings[0].values


# =============================================================================
# 3. KẾT NỐI VÀ LOAD COLLECTION
# =============================================================================
def connect_milvus() -> Collection:
    """Kết nối Milvus và load collection vào memory để search."""
    print(f"Đang kết nối tới Milvus ({MILVUS_HOST}:{MILVUS_PORT})...")
    connections.connect(alias="default", host=MILVUS_HOST, port=MILVUS_PORT)

    collection = Collection(name=COLLECTION_NAME)
    collection.load()
    print(f"Đã load collection '{COLLECTION_NAME}' thành công.\n")
    return collection


# =============================================================================
# 4. HÀM TRUY VẤN
# =============================================================================
def search_disease_info(
    collection: Collection,
    query: str,
    yolo_class_id: int,
    top_k: int = 3,
) -> list:
    """
    Tìm kiếm thông tin bệnh dựa trên câu hỏi và Class ID từ YOLO.

    Args:
        collection:    Đối tượng Collection của pymilvus đã được load.
        query:         Câu hỏi / mô tả triệu chứng từ người dùng hoặc hệ thống.
        yolo_class_id: Class ID từ mô hình YOLO (0–4).
        top_k:         Số lượng kết quả trả về.

    Returns:
        Danh sách dict chứa text, metadata, và similarity score.
    """
    query_vector = embed_query(query)

    search_params = {
        "metric_type": "COSINE",
        "params":      {"nprobe": 16},
    }

    results = collection.search(
        data=[query_vector],
        anns_field="vector",
        param=search_params,
        limit=top_k,
        expr=f"class_id == {yolo_class_id}",
        output_fields=[
            "text", "class_id", "disease_name", "source_file",
            "disease_heading", "section", "sub_section",
        ],
    )

    parsed = []
    for hits in results:
        for hit in hits:
            parsed.append({
                "id":              hit.id,
                "score":           hit.score,
                "text":            hit.entity.get("text"),
                "class_id":        hit.entity.get("class_id"),
                "disease_name":    hit.entity.get("disease_name"),
                "source_file":     hit.entity.get("source_file"),
                "disease_heading": hit.entity.get("disease_heading"),
                "section":         hit.entity.get("section"),
                "sub_section":     hit.entity.get("sub_section"),
            })
    return parsed


def print_results(results: list) -> None:
    """In kết quả truy vấn ra terminal theo định dạng dễ đọc."""
    if not results:
        print("Không tìm thấy kết quả nào.")
        return

    for i, res in enumerate(results, 1):
        section = res.get("section") or res.get("disease_heading") or "N/A"
        print(f"\n[{i}] Section  : {section}")
        print(f"    Score    : {res['score']:.4f}")
        print(f"    Bệnh     : {res['disease_name']}")
        print(f"    Nguồn    : {res['source_file']}")
        print(f"    Nội dung : {res['text'][:300]}...")


# =============================================================================
# 5. DEMO TRUY VẤN
# =============================================================================
def main():
    # Kết nối và load collection
    collection = connect_milvus()

    # --- Demo 1: Phomopsis (class_id = 0) ---
    print("=" * 60)
    print("DEMO TRUY VẤN RAG")
    print("=" * 60)

    queries = [
        {"text": "cây này bị triệu chứng gì?",   "class_id": 0},
        # {"text": "Cách phòng trị bệnh thán thư trên sầu riêng?",         "class_id": 3},
        # {"text": "Bệnh cháy lá Rhizoctonia lây lan như thế nào?",        "class_id": 1},
    ]

    for q in queries:
        disease_label = CLASS_ID_MAP.get(q["class_id"], "Không xác định")
        print(f"\nCâu hỏi : {q['text']}")
        print(f"Class ID : {q['class_id']} ({disease_label})")
        print("-" * 60)

        results = search_disease_info(
            collection=collection,
            query=q["text"],
            yolo_class_id=q["class_id"],
            top_k=3,
        )
        print_results(results)
        print()


if __name__ == "__main__":
    main()
