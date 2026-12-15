"""ดึงและประมวลผล Sentinel-2 จาก Google Earth Engine

ขั้นตอนตาม architecture:
  Sentinel-2 L2A (S2_SR_HARMONIZED) + Cloud Score+
  -> ตัดเมฆ (cs_cdf) -> คัดเฉพาะน้ำ (NDWI > 0)
  -> ดัชนี NDTI, NDCI, B8A/B3 -> ค่าที่ตำแหน่งทุ่น + ภาพ PNG ซ้อนแผนที่

ทุกฟังก์ชันรับ `site` (config.Site) — แต่ละพื้นที่มี AOI, จุดทุ่น และไฟล์ข้อมูลแยกกัน

หมายเหตุ: NDTI ยังไม่ใช่ความขุ่น (NTU) จริง ต้องเทรน Random Forest
กับค่าที่ทุ่นวัดได้ก่อน (ขั้นต่อไปของ F6)
"""
from __future__ import annotations

import datetime as dt
import json
import logging
import re

import ee
import requests

from . import config
from . import estimates

log = logging.getLogger(__name__)

S2_COLLECTION = "COPERNICUS/S2_SR_HARMONIZED"
CSP_COLLECTION = "GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED"
# B6/B7 = red-edge (ไวต่อคลอโรฟิลล์, แนว Beal 2024) · B12 = SWIR2 (ตรวจแสงสะท้อน/ใช้เป็น feature)
BANDS = ["B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B11", "B12"]
INDICES = ["NDWI", "NDTI", "NDCI", "B8A_B3"]
IMAGE_ID_RE = re.compile(r"^[0-9A-Z_]{10,80}$")

VIS_LST = {"bands": ["TEMP"], "min": 24.0, "max": 36.0,
           "palette": ["2c7bb6", "abd9e9", "ffffbf", "fdae61", "d7191c"]}
LANDSAT_KINDS = ("lst", "truecolor")

VIS = {
    "truecolor": {"bands": ["B4", "B3", "B2"], "min": 0.0, "max": 0.25},
    "ndti": {
        "bands": ["NDTI"],
        "min": -0.20,
        "max": 0.30,
        "palette": ["2c7bb6", "abd9e9", "ffffbf", "fdae61", "a6611a"],
    },
    # NDCI (B5−B4)/(B5+B4): ดัชนีคลอโรฟิลล์-a (สาหร่าย) ฟ้า = น้อย → เขียวเข้ม = มาก
    "ndci": {
        "bands": ["NDCI"],
        "min": -0.10,
        "max": 0.30,
        "palette": ["2c7bb6", "abd9e9", "d9f0a3", "78c679", "238443", "004529"],
    },
    # ค่าประมาณจากสูตรงานวิจัย (ดู app/estimates.py) — ยังไม่สอบเทียบ
    "turb": {
        "bands": ["TURB"],
        "min": 0.0,
        "max": 50.0,
        "palette": ["2c7bb6", "abd9e9", "ffffbf", "fdae61", "a6611a"],
    },
    "chla": {
        "bands": ["CHLA"],
        "min": 0.0,
        "max": 60.0,
        "palette": ["2c7bb6", "abd9e9", "d9f0a3", "78c679", "238443", "004529"],
    },
}

_initialized = False


# ---------- การเชื่อมต่อ ----------
def init() -> None:
    """เชื่อม Earth Engine
    - มี GEE_KEY_FILE (ไฟล์ JSON ของ service account): อ่าน client_email และ project_id จากไฟล์
    - ไม่มี: ใช้บัญชีที่ล็อกอินไว้ด้วย `earthengine authenticate`
    """
    global _initialized
    if _initialized:
        return
    project = config.GEE_PROJECT if config.GEE_PROJECT != "your-gee-project-id" else ""
    if config.GEE_KEY_FILE:
        key_path = config.BASE_DIR / config.GEE_KEY_FILE
        if not key_path.exists():
            raise RuntimeError(f"ไม่พบไฟล์คีย์ {key_path}")
        key = json.loads(key_path.read_text(encoding="utf-8"))
        email = config.GEE_SERVICE_ACCOUNT or key.get("client_email", "")
        project = project or key.get("project_id", "")
        if not email or key.get("type") != "service_account":
            raise RuntimeError("ไฟล์ JSON นี้ไม่ใช่คีย์ service account")
        creds = ee.ServiceAccountCredentials(email, str(key_path))
        ee.Initialize(creds, project=project)
        log.info("Earth Engine initialized with service account %s", email)
    else:
        if not project:
            raise RuntimeError("ยังไม่ได้ตั้ง GEE_PROJECT ใน backend/.env")
        ee.Initialize(project=project)
        log.info("Earth Engine initialized (project=%s)", project)
    _initialized = True


def _site(site: config.Site | None) -> config.Site:
    return site or config.get_site()


def aoi(site: config.Site | None = None) -> ee.Geometry:
    return ee.Geometry(config.aoi_geometry_dict(_site(site)))


def buoy_point(site: config.Site | None = None) -> ee.Geometry:
    site = _site(site)
    return ee.Geometry.Point([site.buoy_lon, site.buoy_lat])


# ---------- การประมวลผลภาพ ----------
def prepare(img: ee.Image) -> ee.Image:
    """แปลงเป็น reflectance, ตัดเมฆ, คัดเฉพาะน้ำ แล้วเพิ่มดัชนี"""
    refl = img.select(BANDS).multiply(0.0001)
    clear = img.select("cs_cdf").gte(config.CS_THRESHOLD)
    ndwi = refl.normalizedDifference(["B3", "B8"]).rename("NDWI")
    ndti = refl.normalizedDifference(["B4", "B3"]).rename("NDTI")
    ndci = refl.normalizedDifference(["B5", "B4"]).rename("NDCI")
    ratio = refl.select("B8A").divide(refl.select("B3")).rename("B8A_B3")
    out = refl.addBands([ndwi, ndti, ndci, ratio])
    out = out.updateMask(clear.And(ndwi.gt(config.NDWI_MIN)))
    return ee.Image(out.copyProperties(img, ["system:time_start", "system:index"]))


def collection(start: str, end: str, region: ee.Geometry) -> ee.ImageCollection:
    s2 = (
        ee.ImageCollection(S2_COLLECTION)
        .filterBounds(region)
        .filterDate(start, end)
        .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", config.MAX_SCENE_CLOUD))
    )
    return s2.linkCollection(ee.ImageCollection(CSP_COLLECTION), ["cs_cdf"])


def _image_by_id(image_id: str) -> ee.Image:
    if not IMAGE_ID_RE.match(image_id):
        raise ValueError("image_id ไม่ถูกต้อง")
    s2 = ee.Image(f"{S2_COLLECTION}/{image_id}")
    cs = ee.Image(f"{CSP_COLLECTION}/{image_id}").select("cs_cdf")
    return s2.addBands(cs)


# ---------- ดึงรายการภาพ + ค่าที่ทุ่น ----------
def fetch_scenes(site: config.Site, start: str, end: str, limit: int = 80) -> list[dict]:
    region = aoi(site)
    point = buoy_point(site).buffer(15)  # ~ 3x3 พิกเซล 10 m รอบทุ่น

    def to_feature(img):
        img = ee.Image(img)
        clear = img.select("cs_cdf").gte(config.CS_THRESHOLD)
        prepared = prepare(img)
        clear_frac = clear.reduceRegion(
            reducer=ee.Reducer.mean(), geometry=region, scale=20, maxPixels=1e9
        ).get("cs_cdf")
        water_px = prepared.select("NDTI").reduceRegion(
            reducer=ee.Reducer.count(), geometry=region, scale=20, maxPixels=1e9
        ).get("NDTI")
        at_buoy = prepared.select(BANDS + INDICES).reduceRegion(
            reducer=ee.Reducer.mean(), geometry=point, scale=10, maxPixels=1e6
        )
        props = ee.Dictionary(
            {
                "image_id": img.get("system:index"),
                "time_ms": img.get("system:time_start"),
                "datetime": ee.Date(img.get("system:time_start")).format(
                    "YYYY-MM-dd'T'HH:mm", "Asia/Bangkok"
                ),
                "cloud_pct": img.get("CLOUDY_PIXEL_PERCENTAGE"),
                "tile": img.get("MGRS_TILE"),
                "clear_frac": clear_frac,
                "water_px": water_px,
            }
        )
        return ee.Feature(None, props.combine(at_buoy))

    imgs = collection(start, end, region).sort("system:time_start", False).limit(limit)
    fc = ee.FeatureCollection(imgs.map(to_feature))
    features = fc.getInfo()["features"]
    scenes = []
    for f in features:
        p = f["properties"]
        buoy = {k: p.get(k) for k in BANDS + INDICES}
        scenes.append(
            {
                "image_id": p["image_id"],
                "datetime": p["datetime"],
                "time_ms": p["time_ms"],
                "cloud_pct": round(p.get("cloud_pct") or 0, 1),
                "tile": p.get("tile"),
                "clear_frac": round(p.get("clear_frac") or 0, 3),
                "water_px": int(p.get("water_px") or 0),
                "buoy": buoy,
                "buoy_has_data": buoy.get("NDTI") is not None,
            }
        )
    return scenes


def fetch_range(site: config.Site, start: str, end: str) -> list[dict]:
    """ดึงช่วงยาวโดยแบ่งทีละปี (getInfo ครั้งเดียวทั้งช่วงจะใหญ่เกิน/timeout)
    ปีหนึ่งมีราว 70 ภาพต่อไทล์ จุดที่อยู่รอยต่อไทล์ได้ ~140 จึงตั้งเพดานต่อปีไว้ 400"""
    s0 = dt.date.fromisoformat(start)
    e0 = dt.date.fromisoformat(end)
    out: list[dict] = []
    for y in range(s0.year, e0.year + 1):
        a = max(s0, dt.date(y, 1, 1))
        b = min(e0, dt.date(y + 1, 1, 1))
        if a >= b:
            continue
        got = fetch_scenes(site, a.isoformat(), b.isoformat(), limit=400)
        log.info("[%s] %s → %s: %d ภาพ", site.slug, a, b, len(got))
        out += got
    return out


# ---------- Landsat 8/9: อุณหภูมิผิวน้ำ (Sentinel-2 ไม่มีแบนด์ความร้อน) ----------
# USGS Landsat Collection 2 Level-2:
#   ST_B10 → K = DN × 0.00341802 + 149.0 → °C = K − 273.15
#   SR_Bx  → ρ = DN × 0.0000275 − 0.2 (ใช้ทำหน้ากากน้ำ NDWI = (B3 − B5)/(B3 + B5))
#   SR_B1–SR_B7 เก็บค่าที่จุดทุ่นไว้เป็นข้อมูลขาเข้า Random Forest แหล่งที่สอง
#   (แนวทาง Guo et al. 2021; Fishpond GBA, Remote Sensing 2025 17(13):2277 — RF + Landsat 8/9 OLI)
#   PROCESSING_LEVEL = L2SR → ภาพมีแต่ SR ไม่มีอุณหภูมิ (ST ว่าง)
#   QA_PIXEL บิต 1 dilated cloud, 2 cirrus, 3 cloud, 4 cloud shadow → ตัดทิ้ง
#   ST_QA = ความไม่แน่นอนของอุณหภูมิ (K × 0.01)
LANDSAT_COLLECTIONS = ["LANDSAT/LC08/C02/T1_L2", "LANDSAT/LC09/C02/T1_L2"]
LANDSAT_FIRST_DATE = "2013-03-18"
LANDSAT_BUFFER_M = 45  # ≈ 3×3 พิกเซล 30 ม. รอบทุ่น (แบนด์ความร้อนจริงหยาบ 100 ม.)
# B1 coastal/aerosol 443 · B2 blue 482 · B3 green 561 · B4 red 655 · B5 NIR 865 · B6 SWIR1 1609 · B7 SWIR2 2201 nm
LANDSAT_SR_BANDS = ["SR_B1", "SR_B2", "SR_B3", "SR_B4", "SR_B5", "SR_B6", "SR_B7"]
LANDSAT_SR_INDICES = ["NDWI", "NDTI"]


LANDSAT_ID_RE = re.compile(r"^LC0[89]_\d{6}_\d{8}$")
LANDSAT_TRUECOLOR = {"bands": ["SR_B4", "SR_B3", "SR_B2"], "min": 0.0, "max": 0.25}


def clean_landsat_id(image_id: str) -> str:
    """ข้อมูลรุ่นแรกใช้ merge() ทำให้ system:index มีคำนำหน้า 1_ / 2_ — ตัดทิ้ง"""
    return re.sub(r"^\d+_(?=LC0)", "", image_id or "")


def is_landsat_id(image_id: str) -> bool:
    return bool(LANDSAT_ID_RE.match(image_id or ""))


def landsat_collection(collection: str, start: str, end: str, region: ee.Geometry) -> ee.ImageCollection:
    return (ee.ImageCollection(collection).filterBounds(region).filterDate(start, end)
            .filter(ee.Filter.lt("CLOUD_COVER", config.MAX_SCENE_CLOUD)))


def _landsat_by_id(image_id: str) -> ee.Image:
    if not is_landsat_id(image_id):
        raise ValueError("image_id ของ Landsat ไม่ถูกต้อง")
    return ee.Image(f"LANDSAT/{image_id[:4]}/C02/T1_L2/{image_id}")


def landsat_prepare(img: ee.Image, region: ee.Geometry) -> ee.Image:
    qa = img.select("QA_PIXEL")
    cloudy = qa.bitwiseAnd(0b11110).neq(0)  # บิต 1–4
    sr = img.select(LANDSAT_SR_BANDS).multiply(0.0000275).add(-0.2)
    ndwi = sr.normalizedDifference(["SR_B3", "SR_B5"]).rename("NDWI")
    ndti = sr.normalizedDifference(["SR_B4", "SR_B3"]).rename("NDTI")
    temp = img.select("ST_B10").multiply(0.00341802).add(149.0).subtract(273.15).rename("TEMP")
    unc = img.select("ST_QA").multiply(0.01).rename("TEMP_UNC")
    water = ndwi.gt(config.NDWI_MIN).And(cloudy.Not())
    return temp.addBands([unc, ndwi, ndti, sr]).updateMask(water).clip(region)


def fetch_landsat(site: config.Site, start: str, end: str, limit: int = 200) -> list[dict]:
    out: list[dict] = []
    for c in LANDSAT_COLLECTIONS:
        out += _fetch_landsat_one(site, c, start, end, limit)
    return sorted(out, key=lambda x: x["time_ms"], reverse=True)


def _fetch_landsat_one(site: config.Site, collection: str, start: str, end: str, limit: int) -> list[dict]:
    region = aoi(site)
    point = buoy_point(site).buffer(LANDSAT_BUFFER_M)

    def to_feature(img):
        img = ee.Image(img)
        prep = landsat_prepare(img, region)
        clear = img.select("QA_PIXEL").bitwiseAnd(0b11110).eq(0).rename("CLEAR")
        clear_frac = clear.reduceRegion(reducer=ee.Reducer.mean(), geometry=region, scale=30, maxPixels=1e8).get("CLEAR")
        at = prep.select(["TEMP", "TEMP_UNC"]).reduceRegion(
            reducer=ee.Reducer.mean().combine(ee.Reducer.count(), sharedInputs=True),
            geometry=point, scale=30, maxPixels=1e6)
        pond = prep.select("TEMP").reduceRegion(reducer=ee.Reducer.median(), geometry=region, scale=30, maxPixels=1e8)
        srb = prep.select(LANDSAT_SR_BANDS + LANDSAT_SR_INDICES).reduceRegion(
            reducer=ee.Reducer.mean(), geometry=point, scale=30, maxPixels=1e6)
        sr_n = prep.select("SR_B4").reduceRegion(
            reducer=ee.Reducer.count(), geometry=point, scale=30, maxPixels=1e6).get("SR_B4")
        return ee.Feature(None, {
            "image_id": img.get("system:index"),
            "time_ms": img.get("system:time_start"),
            "datetime": ee.Date(img.get("system:time_start")).format("YYYY-MM-dd'T'HH:mm", "Asia/Bangkok"),
            "spacecraft": img.get("SPACECRAFT_ID"),
            "cloud_cover": img.get("CLOUD_COVER"),
            "temp_c": at.get("TEMP_mean"),
            "temp_unc_k": at.get("TEMP_UNC_mean"),
            "n_px": at.get("TEMP_count"),
            "pond_median_c": pond.get("TEMP"),
            "clear_frac": clear_frac,
            "processing_level": img.get("PROCESSING_LEVEL"),
            "sr": srb,
            "sr_n_px": sr_n,
        })

    imgs = landsat_collection(collection, start, end, region).sort("system:time_start", False).limit(limit)
    feats = ee.FeatureCollection(imgs.map(to_feature)).getInfo()["features"]
    out = []
    for f in feats:
        p = f["properties"]
        t = p.get("temp_c")
        out.append({
            "image_id": p["image_id"],
            "datetime": p["datetime"],
            "time_ms": p["time_ms"],
            "spacecraft": (p.get("spacecraft") or "").replace("LANDSAT_", "Landsat "),
            "cloud_cover": round(p.get("cloud_cover") or 0, 1),
            "temp_c": None if t is None else round(t, 2),
            "temp_unc_k": None if p.get("temp_unc_k") is None else round(p["temp_unc_k"], 2),
            "n_px": int(p.get("n_px") or 0),
            "pond_median_c": None if p.get("pond_median_c") is None else round(p["pond_median_c"], 2),
            "clear_frac": round(p.get("clear_frac") or 0, 3),
            "has_data": t is not None,
            "processing_level": p.get("processing_level"),
            "sr": _round_sr(p.get("sr")),
            "sr_n_px": int(p.get("sr_n_px") or 0),
            "sr_has_data": (p.get("sr") or {}).get("SR_B4") is not None,
        })
    return out


def _round_sr(d: dict | None) -> dict:
    """ค่าสะท้อนผิวน้ำที่จุดทุ่น (ไม่มีหน่วย) — None ถ้าเมฆบัง"""
    d = d or {}
    return {k: None if d.get(k) is None else round(d[k], 5) for k in LANDSAT_SR_BANDS + LANDSAT_SR_INDICES}


def fetch_landsat_range(site: config.Site, start: str, end: str) -> list[dict]:
    s0 = max(dt.date.fromisoformat(start), dt.date.fromisoformat(LANDSAT_FIRST_DATE))
    e0 = dt.date.fromisoformat(end)
    out: list[dict] = []
    for y in range(s0.year, e0.year + 1):
        a = max(s0, dt.date(y, 1, 1))
        b = min(e0, dt.date(y + 1, 1, 1))
        if a >= b:
            continue
        got = fetch_landsat(site, a.isoformat(), b.isoformat())
        log.info("[%s] Landsat %s → %s: %d ภาพ", site.slug, a, b, len(got))
        out += got
    return out


# ---------- ภาพ PNG ซ้อนแผนที่ ----------
def overlay_path(site: config.Site, image_id: str, kind: str):
    return site.overlay_dir / f"{image_id}_{kind}_{config.aoi_key(site)}.png"


def overlay_valid(site: config.Site, url: str | None) -> bool:
    """URL ภาพซ้อนที่บันทึกไว้ ตรงกับพื้นที่และขอบเขตปัจจุบันหรือไม่"""
    return bool(url) and url.startswith(site.overlay_url_prefix + "/") and url.endswith(f"_{config.aoi_key(site)}.png")


def valid_overlays(site: config.Site, overlays: dict | None) -> dict:
    return {k: v for k, v in (overlays or {}).items() if overlay_valid(site, v)}


def make_overlay(site: config.Site, image_id: str, kind: str) -> str:
    """สร้าง PNG ของ AOI (ถ้ายังไม่มี) แล้วคืน URL สำหรับหน้าเว็บ"""
    if is_landsat_id(image_id):
        return make_landsat_overlay(site, image_id, kind)
    if kind not in VIS:
        raise ValueError("kind ต้องเป็น " + " / ".join(VIS))
    path = overlay_path(site, image_id, kind)
    if not path.exists():
        init()
        raw = _image_by_id(image_id)
        if kind == "truecolor":
            # สีจริงไม่ตัดขอบ ให้เห็นบริบทรอบสระ
            vis_img = raw.select(BANDS).multiply(0.0001).visualize(**VIS["truecolor"])
        else:
            # ดัชนี: ตัดให้อยู่ในขอบเขตสระเท่านั้น (นอกเส้นประจะโปร่งใส)
            prepared = prepare(raw).clip(aoi(site))
            if kind in ("turb", "chla"):
                prepared = estimates.add_bands(ee, prepared)
            vis_img = prepared.visualize(**VIS[kind])
        b = config.aoi_bbox(site)
        region = ee.Geometry.Rectangle(b, "EPSG:4326", False)
        url = vis_img.getThumbURL(
            {"region": region, "dimensions": 1024, "format": "png", "crs": "EPSG:4326"}
        )
        r = requests.get(url, timeout=180)
        r.raise_for_status()
        path.write_bytes(r.content)
    return f"{site.overlay_url_prefix}/{path.name}"


def make_landsat_overlay(site: config.Site, image_id: str, kind: str) -> str:
    """ภาพซ้อนของ Landsat: lst = อุณหภูมิผิวน้ำ (°C, เฉพาะพิกเซลน้ำในสระ) · truecolor = สีจริง"""
    if kind not in LANDSAT_KINDS:
        raise ValueError("ภาพ Landsat ใช้ได้เฉพาะ " + " / ".join(LANDSAT_KINDS))
    path = overlay_path(site, image_id, kind)
    if not path.exists():
        init()
        raw = _landsat_by_id(image_id)
        if kind == "truecolor":
            vis_img = raw.select(LANDSAT_TRUECOLOR["bands"]).multiply(0.0000275).add(-0.2).visualize(**LANDSAT_TRUECOLOR)
        else:
            vis_img = landsat_prepare(raw, aoi(site)).visualize(**VIS_LST)
        region = ee.Geometry.Rectangle(config.aoi_bbox(site), "EPSG:4326", False)
        url = vis_img.getThumbURL({"region": region, "dimensions": 512, "format": "png", "crs": "EPSG:4326"})
        r = requests.get(url, timeout=180)
        r.raise_for_status()
        path.write_bytes(r.content)
    return f"{site.overlay_url_prefix}/{path.name}"


# ---------- งานหลัก: ดึงข้อมูลรอบใหม่ ----------
def load_store(site: config.Site | None = None) -> dict:
    f = _site(site).scenes_file
    if f.exists():
        return json.loads(f.read_text(encoding="utf-8"))
    return {"updated_at": None, "scenes": []}


def save_store(site: config.Site, store: dict) -> None:
    tmp = site.scenes_file.with_suffix(".tmp")
    tmp.write_text(json.dumps(store, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(site.scenes_file)


# ภาพ Sentinel-2 L2A ชุดแรกใน GEE (ที่สระของเราภาพแรกคือ 2018-02-11)
S2_SR_FIRST_DATE = "2017-03-28"


def refresh(site: config.Site | None = None, days: int | None = None, start: str | None = None,
            auto_overlays: bool = True) -> dict:
    """ดึงภาพช่วงล่าสุด `days` วัน (ค่าเริ่มต้น LOOKBACK_DAYS) หรือตั้งแต่วันที่ `start`
    แล้วรวมกับของเดิม (ภาพเก่าที่เคยดึงไว้ไม่หาย)"""
    site = _site(site)
    init()
    end = dt.date.today() + dt.timedelta(days=1)
    if start:
        start_d = max(dt.date.fromisoformat(start), dt.date.fromisoformat(S2_SR_FIRST_DATE))
    else:
        start_d = end - dt.timedelta(days=days or config.LOOKBACK_DAYS)
    log.info("[%s] Fetching Sentinel-2 %s → %s", site.slug, start_d, end)
    scenes = fetch_range(site, start_d.isoformat(), end.isoformat())
    scenes.sort(key=lambda s: s["time_ms"], reverse=True)  # สร้างภาพซ้อนอัตโนมัติให้ภาพใหม่ก่อน

    store = load_store(site)
    # Landsat (อุณหภูมิ) — พังได้โดยไม่กระทบ Sentinel-2
    landsat_old = {clean_landsat_id(x["image_id"]): {**x, "image_id": clean_landsat_id(x["image_id"])}
                   for x in store.get("landsat", [])}
    landsat_new = 0
    try:
        log.info("[%s] Fetching Landsat 8/9 %s → %s", site.slug, start_d, end)
        for x in fetch_landsat_range(site, start_d.isoformat(), end.isoformat()):
            landsat_new += x["image_id"] not in landsat_old
            landsat_old[x["image_id"]] = x
    except Exception as e:
        log.warning("[%s] Landsat failed: %s", site.slug, e)
    old = {s["image_id"]: s for s in store.get("scenes", [])}
    made = 0
    for s in scenes:
        # ภาพที่สร้างจากขอบเขตเก่าทิ้งไป (สร้างใหม่ตามขอบเขตปัจจุบัน)
        s["overlays"] = valid_overlays(site, old.get(s["image_id"], {}).get("overlays"))
        good = s["clear_frac"] >= config.MIN_CLEAR_FRAC and s["water_px"] > 0
        if auto_overlays and good and made < config.MAX_AUTO_OVERLAYS and not s["overlays"]:
            try:
                s["overlays"] = {k: make_overlay(site, s["image_id"], k) for k in VIS}
                made += 1
            except Exception as e:  # ภาพเดียวพังไม่ควรหยุดทั้งรอบ
                log.warning("overlay failed %s: %s", s["image_id"], e)
        old[s["image_id"]] = s

    for s in old.values():  # ภาพที่ไม่ได้อยู่ในรอบนี้ก็ล้างลิงก์ที่ไม่ตรงขอบเขตด้วย
        s["overlays"] = valid_overlays(site, s.get("overlays"))
    merged = sorted(old.values(), key=lambda s: s["time_ms"], reverse=True)
    store = {
        "updated_at": dt.datetime.now().isoformat(timespec="seconds"),
        "site": site.slug,
        "aoi_bbox": config.aoi_bbox(site),
        "aoi_name": config.aoi_name(site),
        "aoi_key": config.aoi_key(site),
        "buoy": {"lon": site.buoy_lon, "lat": site.buoy_lat},
        "scenes": merged,
        "landsat": sorted(landsat_old.values(), key=lambda x: x["time_ms"], reverse=True),
    }
    save_store(site, store)
    return {"site": site.slug, "fetched": len(scenes), "new_overlays": made, "total": len(merged),
            "first": merged[-1]["datetime"] if merged else None,
            "landsat_total": len(landsat_old), "landsat_new": landsat_new}
