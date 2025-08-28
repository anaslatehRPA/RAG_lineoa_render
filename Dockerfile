# ตัวอย่าง Dockerfile สำหรับ Render
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

# ติดตั้ง dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# คัดลอกซอร์สโค้ดและข้อมูล (รวม app/data)
COPY app ./app

# ให้แอปรู้ว่า data อยู่ตรงไหน (ปรับ path ให้ตรงโปรเจกต์คุณ)
ENV DATA_ROOT=/app/app/data
# หลีกเลี่ยงการ fix PORT=8080; Render จะตั้ง $PORT มาให้เอง

# เปิดพอร์ตตามที่ Render จะตั้งให้ใน runtime ผ่าน env PORT
# CMD/ENTRYPOINT ควรสั่งให้แอปฟัง 0.0.0.0:$PORT
# ตัวอย่าง Flask (ปรับให้ตรง entry ของคุณ):
# CMD ["python", "-m", "app.main"]
# หรือใช้ gunicorn (ปรับโมดูล:วัตถุแอปให้ถูกต้อง เช่น app.main:app)
CMD ["bash", "-lc", "gunicorn -b 0.0.0.0:${PORT:-8080} app.main:app"]