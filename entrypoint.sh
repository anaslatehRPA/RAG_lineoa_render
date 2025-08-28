#!/bin/sh
set -e
# รัน Flask อย่างเดียว (เราแยก ngrok ไปเป็น service อื่น)
python app/main.py