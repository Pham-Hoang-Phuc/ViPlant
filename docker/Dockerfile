# =============================================================================
# ViPlant — Dockerfile cho Python App Container
# =============================================================================
# Build context: thư mục GỐC của dự án (không phải docker/)
# Dùng với: docker-compose.yaml ở root
# =============================================================================

FROM python:3.10-slim

# Cài các công cụ hệ thống cần thiết để build một số Python package
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        build-essential \
        curl \
    && rm -rf /var/lib/apt/lists/*

# Thư mục làm việc bên trong container
WORKDIR /app

# Copy requirements trước (tận dụng Docker layer cache)
# Nếu requirements.txt không đổi → Docker không cài lại lib khi rebuild
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy toàn bộ source code và data vào container
COPY src/ ./src/
COPY data/ ./data/

# Giữ container chạy ngầm — người dùng exec vào để chạy script thủ công
# Ví dụ: docker exec -it viplant-app python src/ingest.py
CMD ["tail", "-f", "/dev/null"]
