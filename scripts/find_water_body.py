"""หาขอบเขตแหล่งน้ำจากภาพ Sentinel-2 จริง แล้วเขียนไฟล์ AOI ของพื้นที่นั้น
(ใช้พิกัดทุ่นของพื้นที่เป็นจุดตั้งต้น)
    --site botanic  -> config/aoi.geojson          (ค่าเริ่มต้น)
    --site medical  -> config/aoi_medical.geojson

รัน (จากโฟลเดอร์ backend):
    python -m scripts.find_water_body                 # หาแหล่งน้ำที่จุดทุ่นอยู่ (ใกล้สุดก่อน)
    python -m scripts.find_water_body --site medical  # พื้นที่ศูนย์การแพทย์
    python -m scripts.find_water_body --pick 2        # เลือกแหล่งน้ำลำดับที่ 2 จากรายการ
    python -m scripts.find_water_body --set-buoy      # ย้ายจุดทุ่นไปจุดที่ห่างตลิ่งที่สุดด้วย
    python -m scripts.find_water_body --dry-run       # แสดงอย่างเดียว ไม่เขียนไฟล์
"""
import argparse
import datetime as dt
import json
import re

import ee

from app import config, gee_client

UTM = "EPSG:32647"  # UTM โซน 47N ครอบคลุมนครศรีธรรมราช
RAI = 1600.0


def median_ndwi(region: ee.Geometry, days: int) -> ee.Image:
    end = dt.date.today()
    start = end - dt.timedelta(days=days)
    col = gee_client.collection(start.isoformat(), end.isoformat(), region)

    def ndwi(img):
        refl = img.select(["B3", "B8"]).multiply(0.0001)
        clear = img.select("cs_cdf").gte(config.CS_THRESHOLD)
        return refl.normalizedDifference(["B3", "B8"]).rename("NDWI").updateMask(clear)

    return col.map(ndwi).median(), col.size()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--site", default=config.DEFAULT_SITE, choices=list(config.SITES),
                    help="พื้นที่ที่จะหาขอบเขต (กำหนดจุดตั้งต้น ชื่อ และไฟล์ที่เขียน)")
    ap.add_argument("--lat", type=float, default=None, help="ค่าเริ่มต้น = จุดทุ่นของพื้นที่")
    ap.add_argument("--lon", type=float, default=None)
    ap.add_argument("--radius", type=float, default=800, help="รัศมีค้นหา (เมตร)")
    ap.add_argument("--days", type=int, default=365, help="ใช้ภาพย้อนหลังกี่วันทำค่ามัธยฐาน")
    ap.add_argument("--ndwi", type=float, default=config.NDWI_MIN, help="เกณฑ์ NDWI ของน้ำ")
    ap.add_argument("--min-area", type=float, default=3000, help="ตัดแหล่งน้ำเล็กกว่านี้ (ตร.ม.)")
    ap.add_argument("--pick", type=int, default=1, help="เลือกแหล่งน้ำลำดับที่เท่าไรจากรายการ")
    ap.add_argument("--name", default=None, help="ค่าเริ่มต้น = ชื่อพื้นที่")
    ap.add_argument("--set-buoy", action="store_true", help="ตั้งจุดทุ่นเป็นจุดที่ห่างตลิ่งที่สุด")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    site = config.get_site(a.site)
    a.lat = site.buoy_lat if a.lat is None else a.lat
    a.lon = site.buoy_lon if a.lon is None else a.lon
    a.name = a.name or site.name
    print(f"พื้นที่: {site.slug} — {a.name} (จุดตั้งต้น {a.lat:.6f}, {a.lon:.6f})")

    gee_client.init()
    seed = ee.Geometry.Point([a.lon, a.lat])
    search = seed.buffer(a.radius)

    med, n = median_ndwi(search, a.days)
    print(f"ใช้ภาพ Sentinel-2 {n.getInfo()} ภาพ (ย้อนหลัง {a.days} วัน) ทำค่ามัธยฐาน NDWI")
    water = med.gt(a.ndwi).selfMask().rename("water").toByte()

    vectors = water.reduceToVectors(
        geometry=search, crs=UTM, scale=10, geometryType="polygon",
        eightConnected=True, labelProperty="water", maxPixels=1e9, bestEffort=True,
    )
    vectors = vectors.map(lambda f: f.set({
        "area_m2": f.geometry().area(1),
        "dist_m": f.geometry().distance(seed, 1),
    }))
    vectors = vectors.filter(ee.Filter.gt("area_m2", a.min_area)).sort("dist_m").limit(10)
    feats = vectors.getInfo()["features"]
    if not feats:
        print("ไม่พบแหล่งน้ำ ลองเพิ่ม --radius หรือลด --ndwi (เช่น 0.0)")
        return

    print("\nแหล่งน้ำที่พบ (ใกล้จุดทุ่นก่อน; ห่าง 0 ม. = จุดทุ่นอยู่ในแหล่งน้ำนี้):")
    for i, f in enumerate(feats, 1):
        p = f["properties"]
        print(f"  {i}. พื้นที่ {p['area_m2']:,.0f} ตร.ม. (~{p['area_m2']/RAI:,.0f} ไร่) "
              f"ห่างจุดทุ่น {p['dist_m']:,.0f} ม.")
    if not 1 <= a.pick <= len(feats):
        print("ค่า --pick อยู่นอกรายการ")
        return
    chosen = feats[a.pick - 1]
    poly = ee.Geometry(chosen["geometry"])
    print(f"\nเลือกลำดับที่ {a.pick}")

    # จุดวางทุ่น = จุดในแหล่งน้ำที่ห่างตลิ่งที่สุด
    # คำนวณแบบเวกเตอร์: สุ่มจุดในโพลิกอน แล้ววัดระยะถึง "นอกแหล่งน้ำ" (รวมเกาะกลางน้ำ)
    shape = poly.simplify(2)
    outside = shape.buffer(100, 1).bounds(1).difference(shape, 1)
    cand = ee.FeatureCollection.randomPoints(shape, 1500, 1)
    cand = cand.map(lambda f: f.set("dist_m", f.geometry().distance(outside, 1)))
    pts = [cand.sort("dist_m", False).first().getInfo()]
    best = max(pts, key=lambda f: f["properties"]["dist_m"])
    blon, blat = best["geometry"]["coordinates"]
    if chosen["properties"]["dist_m"] > 0:
        print("คำเตือน: จุดทุ่นใน .env ไม่ได้อยู่บนพิกเซลน้ำของแหล่งน้ำนี้ (อาจติดตลิ่ง/ต้นไม้ หรือพิกัดคลาดเล็กน้อย)")
    print(f"จุดที่ห่างตลิ่งที่สุด: lat {blat:.6f}, lon {blon:.6f} "
          f"(ห่างตลิ่งราว {best['properties']['dist_m']:.0f} ม.)")
    if best["properties"]["dist_m"] < 30:
        print("คำเตือน: อ่างแคบ จุดกลางห่างตลิ่งไม่ถึง 30 ม. พิกเซล 20 ม. อาจปนบก")

    aoi_geom = poly.buffer(20, 1).simplify(5).getInfo()
    if a.dry_run:
        print("\n--dry-run: ไม่ได้เขียนไฟล์")
        return

    aoi = {"type": "FeatureCollection", "features": [{
        "type": "Feature",
        "properties": {"name": a.name, "area_m2": round(chosen["properties"]["area_m2"]),
                       "source": f"Sentinel-2 median NDWI > {a.ndwi}, {dt.date.today()}"},
        "geometry": aoi_geom}]}
    site.aoi_file.parent.mkdir(parents=True, exist_ok=True)
    site.aoi_file.write_text(json.dumps(aoi, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"เขียน {site.aoi_file}")

    env = config.BASE_DIR / ".env"
    if not a.set_buoy:
        print("คงจุดทุ่นเดิมใน .env (ใช้ --set-buoy ถ้าต้องการย้ายไปจุดที่ห่างตลิ่งที่สุด)")
    elif env.exists():
        s = env.read_text(encoding="utf-8")
        for key, val in ((f"{site.env_prefix}LON", blon), (f"{site.env_prefix}LAT", blat)):
            line = f"{key}={val:.6f}"
            if re.search(rf"(?m)^{key}=", s):
                s = re.sub(rf"(?m)^{key}=.*$", line, s)
            else:
                s = s.rstrip("\n") + "\n" + line + "\n"
        env.write_text(s, encoding="utf-8")
        print(f"อัปเดต {site.env_prefix}LON / {site.env_prefix}LAT ใน .env แล้ว")
    else:
        print(f"ยังไม่มี .env — ใส่ค่า {site.env_prefix}LON / {site.env_prefix}LAT ด้านบนเองหลังสร้างไฟล์")
    print("\nต่อไป: รีสตาร์ท uvicorn แล้วกด 'ดึงข้อมูลใหม่' บนหน้าเว็บ"
          f" (ถ้าเคยดึงพื้นที่นี้ด้วยกรอบชั่วคราว ให้ลบ {site.overlay_dir} ก่อน เพราะภาพเก่าคนละขอบเขต)")


if __name__ == "__main__":
    main()
