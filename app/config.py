"""อ่านค่าตั้งจาก backend/.env และรายการพื้นที่ศึกษา (sites)"""
import hashlib
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")


def _f(name: str, default: str) -> float:
    return float(os.getenv(name, default))


GEE_PROJECT = os.getenv("GEE_PROJECT", "").strip()
GEE_SERVICE_ACCOUNT = os.getenv("GEE_SERVICE_ACCOUNT", "").strip()
GEE_KEY_FILE = os.getenv("GEE_KEY_FILE", "").strip()

LOOKBACK_DAYS = int(os.getenv("LOOKBACK_DAYS", "365"))
NDWI_MIN = _f("NDWI_MIN", "0.05")
MAX_SCENE_CLOUD = _f("MAX_SCENE_CLOUD", "80")
CS_THRESHOLD = _f("CS_THRESHOLD", "0.60")
MIN_CLEAR_FRAC = _f("MIN_CLEAR_FRAC", "0.30")
MAX_AUTO_OVERLAYS = int(os.getenv("MAX_AUTO_OVERLAYS", "20"))

ENABLE_SCHEDULER = os.getenv("ENABLE_SCHEDULER", "1") == "1"
CORS_ORIGINS = [o.strip() for o in os.getenv("CORS_ORIGINS", "http://localhost:3000").split(",") if o.strip()]
SCHEDULE_HOUR = int(os.getenv("SCHEDULE_HOUR", "18"))

DATA_DIR = BASE_DIR / "data"
STATIC_DIR = Path(__file__).resolve().parent / "static"


# ---------- พื้นที่ศึกษา ----------
@dataclass(frozen=True)
class Site:
    slug: str            # ใช้ใน URL: /api/<slug>/...
    name: str
    buoy_lon: float
    buoy_lat: float
    aoi_file: Path       # ขอบเขตแหล่งน้ำ (สร้างด้วย scripts.find_water_body --site <slug>)
    data_dir: Path       # เก็บ satellite_scenes.json + overlays/ แยกกันต่อพื้นที่
    env_prefix: str      # คำนำหน้าคีย์พิกัดทุ่นใน .env
    # พื้นที่ที่ตัดออกจาก AOI (เช่น แผงโซลาร์ลอยน้ำ) — โพลิกอนต้องอยู่ข้างในแหล่งน้ำ จะกลายเป็น "รู"
    # แยกไฟล์ไว้ เพื่อให้รัน find_water_body ใหม่ได้โดยไม่ต้องวาดซ้ำ
    exclude_file: Path | None = None

    @property
    def scenes_file(self) -> Path:
        return self.data_dir / "satellite_scenes.json"

    @property
    def overlay_dir(self) -> Path:
        return self.data_dir / "overlays"

    @property
    def overlay_url_prefix(self) -> str:
        return f"/overlays/{self.slug}"


SITES: dict[str, Site] = {
    # พื้นที่เดิม: ใช้ไฟล์/คีย์ .env ชุดเดิมทั้งหมด (ข้อมูลที่ดึงไว้แล้วใช้ต่อได้)
    "botanic": Site(
        slug="botanic",
        name="Walailak Botanic Park (WBP)",
        buoy_lon=_f("BUOY_LON", "99.882260"),
        buoy_lat=_f("BUOY_LAT", "8.638917"),
        aoi_file=BASE_DIR / os.getenv("AOI_FILE", "config/aoi.geojson"),
        data_dir=DATA_DIR,
        env_prefix="BUOY_",
    ),
    "medical": Site(
        slug="medical",
        name="ศูนย์การแพทย์ มหาวิทยาลัยวลัยลักษณ์",
        buoy_lon=_f("MEDICAL_BUOY_LON", "99.915904"),
        buoy_lat=_f("MEDICAL_BUOY_LAT", "8.632250"),
        aoi_file=BASE_DIR / os.getenv("MEDICAL_AOI_FILE", "config/aoi_medical.geojson"),
        data_dir=DATA_DIR / "medical",
        env_prefix="MEDICAL_BUOY_",
        exclude_file=BASE_DIR / "config" / "exclude_medical.geojson",  # แผงโซลาร์ลอยน้ำ
    ),
}
DEFAULT_SITE = "botanic"
SITE_PATTERN = "^(" + "|".join(SITES) + ")$"

for _s in SITES.values():
    _s.overlay_dir.mkdir(parents=True, exist_ok=True)

# ชื่อเดิม (สคริปต์เก่า/โค้ดที่ยังอ้างถึง) = พื้นที่ botanic
AOI_FILE = SITES[DEFAULT_SITE].aoi_file
BUOY_LON = SITES[DEFAULT_SITE].buoy_lon
BUOY_LAT = SITES[DEFAULT_SITE].buoy_lat
OVERLAY_DIR = SITES[DEFAULT_SITE].overlay_dir
SCENES_FILE = SITES[DEFAULT_SITE].scenes_file


def get_site(slug: str | None = None) -> Site:
    try:
        return SITES[slug or DEFAULT_SITE]
    except KeyError:
        raise ValueError(f"ไม่รู้จักพื้นที่ '{slug}' (มี: {', '.join(SITES)})")


def _fallback_aoi(site: Site) -> dict:
    """ยังไม่มีไฟล์ขอบเขต: ใช้กรอบสี่เหลี่ยม ~500 ม. รอบจุดทุ่นไปก่อน
    (หน้ากาก NDWI จะเก็บเฉพาะพิกเซลน้ำอยู่แล้ว)"""
    dlat = 250 / 111_320
    dlon = 250 / (111_320 * math.cos(math.radians(site.buoy_lat)))
    x, y = site.buoy_lon, site.buoy_lat
    ring = [[x - dlon, y - dlat], [x + dlon, y - dlat], [x + dlon, y + dlat], [x - dlon, y + dlat], [x - dlon, y - dlat]]
    return {"type": "Feature", "properties": {"name": site.name, "provisional": True},
            "geometry": {"type": "Polygon", "coordinates": [ring]}}


def load_aoi_geojson(site: Site | None = None) -> dict:
    site = site or get_site()
    if not site.aoi_file.exists():
        return _fallback_aoi(site)
    return json.loads(site.aoi_file.read_text(encoding="utf-8"))


def _first_feature(gj: dict) -> dict:
    if gj.get("type") == "FeatureCollection":
        return gj["features"][0]
    if gj.get("type") == "Feature":
        return gj
    return {"type": "Feature", "properties": {}, "geometry": gj}


def _inside(pt, ring) -> bool:
    """จุดอยู่ในวง (ray casting)"""
    x, y = pt
    hit = False
    for (x1, y1), (x2, y2) in zip(ring, ring[1:]):
        if (y1 > y) != (y2 > y) and x < (x2 - x1) * (y - y1) / (y2 - y1) + x1:
            hit = not hit
    return hit


def _exclusions(site: Site) -> list[list]:
    """วงนอกของแต่ละโพลิกอนในไฟล์ exclude"""
    if not site.exclude_file or not site.exclude_file.exists():
        return []
    gj = json.loads(site.exclude_file.read_text(encoding="utf-8"))
    feats = gj["features"] if gj.get("type") == "FeatureCollection" else [_first_feature(gj)]
    rings = []
    for f in feats:
        g = f["geometry"]
        polys = [g["coordinates"]] if g["type"] == "Polygon" else g["coordinates"] if g["type"] == "MultiPolygon" else []
        rings += [p[0] for p in polys]
    return rings


def _feature(site: Site | None) -> dict:
    site = site or get_site()
    feat = _first_feature(load_aoi_geojson(site))
    holes = _exclusions(site)
    if not holes or feat["geometry"]["type"] != "Polygon":
        return feat
    outer = feat["geometry"]["coordinates"][0]
    added = [h for h in holes if all(_inside(p, outer) for p in h[:-1])]
    if len(added) != len(holes):
        import logging
        logging.getLogger(__name__).warning("[%s] พื้นที่ตัดออกบางส่วนไม่ได้อยู่ในขอบเขตแหล่งน้ำ ข้ามไป", site.slug)
    geom = {"type": "Polygon", "coordinates": feat["geometry"]["coordinates"] + added}
    return {**feat, "geometry": geom}


def _walk(coords, out):
    if isinstance(coords[0], (int, float)):
        out.append(coords)
    else:
        for c in coords:
            _walk(c, out)


def aoi_geometry_dict(site: Site | None = None) -> dict:
    return _feature(site)["geometry"]


def aoi_name(site: Site | None = None) -> str:
    return (_feature(site).get("properties") or {}).get("name") or (site or get_site()).name


def aoi_provisional(site: Site | None = None) -> bool:
    return bool((_feature(site).get("properties") or {}).get("provisional"))


def aoi_key(site: Site | None = None) -> str:
    """ลายนิ้วมือของขอบเขต (8 ตัวอักษร) ใส่ในชื่อไฟล์ภาพซ้อน
    ถ้าขอบเขตเปลี่ยน (เช่นรัน find_water_body ใหม่) ภาพเก่าจะไม่ถูกนำมาใช้ผิดกรอบ"""
    geom = json.dumps(aoi_geometry_dict(site), sort_keys=True, separators=(",", ":"))
    return hashlib.sha1(geom.encode("utf-8")).hexdigest()[:8]


def aoi_bbox(site: Site | None = None) -> list[float]:
    """[min_lon, min_lat, max_lon, max_lat] ของ AOI"""
    pts: list = []
    _walk(aoi_geometry_dict(site)["coordinates"], pts)
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    return [min(xs), min(ys), max(xs), max(ys)]
