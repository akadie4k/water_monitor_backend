"""ทดสอบว่าเชื่อม Earth Engine ได้ และมีภาพ Sentinel-2 ในพื้นที่ศึกษา
รัน:  python -m scripts.check_gee   (จากโฟลเดอร์ backend)
"""
import datetime as dt

from app import config, gee_client

gee_client.init()
end = dt.date.today()
start = end - dt.timedelta(days=60)
col = gee_client.collection(start.isoformat(), end.isoformat(), gee_client.aoi())
n = col.size().getInfo()
print(f"OK: project={config.GEE_PROJECT}")
print(f"AOI bbox = {config.aoi_bbox()}")
print(f"Sentinel-2 images in last 60 days (cloud < {config.MAX_SCENE_CLOUD}%): {n}")
if n:
    first = col.sort("system:time_start", False).first()
    print("Latest:", first.get("system:index").getInfo(),
          "bands:", first.bandNames().getInfo())
