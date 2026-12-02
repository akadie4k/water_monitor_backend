"""ดึงข้อมูลหนึ่งรอบจาก command line (ไม่ต้องเปิดเว็บ)
รัน:  python -m scripts.fetch_once                 # ทุกพื้นที่
      python -m scripts.fetch_once botanic medical  # เฉพาะที่ระบุ
"""
import logging
import sys

from app import config, gee_client

logging.basicConfig(level=logging.INFO)
for slug in sys.argv[1:] or list(config.SITES):
    print(gee_client.refresh(config.get_site(slug)))
