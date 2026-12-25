FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app ./app
COPY scripts ./scripts

EXPOSE 8000
# ใช้ worker เดียวเท่านั้น ถ้ามีหลาย worker งานดึงภาพประจำวันจะรันซ้ำ
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
