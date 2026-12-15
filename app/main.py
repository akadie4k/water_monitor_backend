"""FastAPI app (ต้นแบบ) — ส่วนดาวเทียมของ Smart Water Buoy

แต่ละพื้นที่มี endpoint แยกกัน (ดูรายการได้ที่ /api/sites):
    /api/botanic/...   Walailak Botanic Park
    /api/medical/...   ศูนย์การแพทย์ มหาวิทยาลัยวลัยลักษณ์
        GET  /api/<site>/aoi
        GET  /api/<site>/satellite/scenes
        POST /api/<site>/satellite/refresh
        GET  /api/<site>/satellite/overlay/<image_id>?kind=ndti
        GET  /api/<site>/satellite/timeseries
ที่อยู่เดิมแบบไม่มีชื่อพื้นที่ (/api/satellite/..., /api/aoi) ยังใช้ได้ = botanic

รันด้วย uvicorn worker เดียว (ถ้าหลาย worker งานตั้งเวลาจะรันซ้ำ):
    uvicorn app.main:app --reload
"""
import logging
import threading
from contextlib import asynccontextmanager

from fastapi import APIRouter, FastAPI, HTTPException, Path, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from . import config, estimates, gee_client, sensors

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("app")

# ล็อกแยกต่อพื้นที่: ดึงสองพื้นที่พร้อมกันได้ แต่พื้นที่เดียวกันห้ามซ้อน
_refresh_locks = {slug: threading.Lock() for slug in config.SITES}
_scheduler = None


def run_refresh(site: config.Site) -> dict:
    lock = _refresh_locks[site.slug]
    if not lock.acquire(blocking=False):
        raise RuntimeError("กำลังดึงข้อมูลพื้นที่นี้อยู่ รอให้รอบนี้เสร็จก่อน")
    try:
        return gee_client.refresh(site)
    finally:
        lock.release()


def _scheduled_job():
    for site in config.SITES.values():
        try:
            log.info("Scheduled satellite job [%s]: %s", site.slug, run_refresh(site))
        except Exception as e:  # พื้นที่หนึ่งพังไม่ควรหยุดพื้นที่อื่น
            log.error("Scheduled satellite job [%s] failed: %s", site.slug, e)


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _scheduler
    if config.ENABLE_SCHEDULER:
        from apscheduler.schedulers.background import BackgroundScheduler

        _scheduler = BackgroundScheduler(timezone="Asia/Bangkok")
        _scheduler.add_job(_scheduled_job, "cron", hour=config.SCHEDULE_HOUR, minute=0,
                           id="satellite_daily", replace_existing=True)
        _scheduler.start()
        log.info("Scheduler on: satellite job daily at %02d:00 (%s)", config.SCHEDULE_HOUR, ", ".join(config.SITES))
    yield
    if _scheduler:
        _scheduler.shutdown(wait=False)


app = FastAPI(title="Smart Water Buoy API (prototype)", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=config.CORS_ORIGINS,  # Next.js dashboard (frontend/)
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)
# ภาพซ้อนแผนที่แยกโฟลเดอร์ต่อพื้นที่ (ชื่อภาพซ้ำกันได้เพราะอยู่ไทล์ T47PNK เดียวกัน)
for _s in config.SITES.values():
    app.mount(_s.overlay_url_prefix, StaticFiles(directory=_s.overlay_dir), name=f"overlays-{_s.slug}")
# ที่อยู่เดิม /overlays/<ไฟล์> ที่บันทึกไว้ใน satellite_scenes.json ของ botanic
app.mount("/overlays", StaticFiles(directory=config.SITES[config.DEFAULT_SITE].overlay_dir), name="overlays")


# ---------- endpoint ต่อพื้นที่ ----------
def site_info(site: config.Site) -> dict:
    return {
        "slug": site.slug,
        "name": site.name,
        "buoy": {"lon": site.buoy_lon, "lat": site.buoy_lat},
        "aoi_ready": not config.aoi_provisional(site),
    }


def scenes(site: config.Site) -> dict:
    store = gee_client.load_store(site)
    store["site"] = site.slug
    store["aoi_bbox"] = config.aoi_bbox(site)
    store["aoi_name"] = config.aoi_name(site)
    store["aoi_key"] = config.aoi_key(site)
    store.setdefault("buoy", {"lon": site.buoy_lon, "lat": site.buoy_lat})
    cal = sensors.load_calibration(site)
    store["calibration"] = sensors.summary(site)
    ls_all = store.get("landsat", [])
    store["landsat_summary"] = {
        "total": len(ls_all),
        "with_data": sum(1 for x in ls_all if sensors.landsat_qc(x) is None),
        "first": ls_all[-1]["datetime"] if ls_all else None,
        "max_days": sensors.LANDSAT_MAX_DAYS,
    }
    store.pop("landsat", None)  # รายการเต็มดูได้ที่ /satellite/landsat
    for s in store.get("scenes", []):
        ls = sensors.nearest_landsat(s, ls_all)
        s["sensors"] = sensors.estimate(site, s, cal, landsat=ls)  # ค่าประมาณเซนเซอร์ 5 ตัว
        # ลิงก์ภาพที่สร้างจากขอบเขตเก่าไม่ส่งไป หน้าเว็บจะขอสร้างใหม่เอง
        s["overlays"] = gee_client.valid_overlays(site, s.get("overlays"))
        estimates.add_to_scene(s)  # ค่าประมาณ FNU / µg/L (คำนวณใหม่ทุกครั้ง ข้อมูลเก่าก็ได้ด้วย)
    return store


def landsat_scenes(site: config.Site) -> list[dict]:
    store = gee_client.load_store(site)
    cal = sensors.load_calibration(site)
    s2 = [x for x in store.get("scenes", []) if x.get("buoy_has_data")]
    out = []
    for x in store.get("landsat", []):
        x = {**x, "image_id": gee_client.clean_landsat_id(x["image_id"])}
        near = min(s2, key=lambda y: abs(y["time_ms"] - x["time_ms"]), default=None)
        days = None if near is None else abs(near["time_ms"] - x["time_ms"]) / 86_400_000
        base = near if near is not None and days <= sensors.LANDSAT_MAX_DAYS else {
            "datetime": x["datetime"], "time_ms": x["time_ms"], "buoy_has_data": False, "buoy": {}}
        qc = sensors.landsat_qc(x)
        match = None
        if qc is None:
            match = {"temp_c": x["temp_c"], "date": x["datetime"], "days_apart": 0,
                     "spacecraft": x.get("spacecraft"), "unc_k": x.get("temp_unc_k"), "image_id": x["image_id"]}
        est = sensors.estimate(site, base, cal, landsat=match)
        if base is near:
            est["turbidity"]["s2"] = {"date": near["datetime"], "days_apart": round(days, 1), "image_id": near["image_id"]}
        else:
            est["turbidity"].update(needs="cloud", note=f"ไม่มีภาพ Sentinel-2 ที่เห็นจุดทุ่นภายใน ±{sensors.LANDSAT_MAX_DAYS} วัน")
        if qc:
            est["temp"].update(needs="cloud", note=qc)
        for k, v in sensors.landsat_rf(site, x, cal).items():  # DO/pH/TDS จากแบนด์ SR ของภาพ Landsat นี้เอง
            est[k] = {**v, **({"do_sat": est[k].get("do_sat")} if k == "do" else {})}
        out.append({
            "source": "landsat",
            "image_id": x["image_id"],
            "datetime": x["datetime"],
            "time_ms": x["time_ms"],
            "cloud_pct": x.get("cloud_cover", 0),
            "tile": x.get("spacecraft") or "Landsat",
            "clear_frac": x.get("clear_frac", 1.0 if x.get("has_data") else 0.0),
            "water_px": x.get("n_px", 0),
            "buoy": {"TEMP": x.get("temp_c"), "TEMP_POND": x.get("pond_median_c"), "TEMP_UNC": x.get("temp_unc_k"),
                     **(x.get("sr") or {})},
            "buoy_has_data": qc is None,
            "qc_note": qc,
            "sensors": est,
            "overlays": {},
        })
    return out


def refresh(site: config.Site) -> dict:
    try:
        return run_refresh(site)
    except RuntimeError as e:
        raise HTTPException(status_code=409, detail=str(e))
    except Exception as e:
        log.exception("refresh failed [%s]", site.slug)
        raise HTTPException(status_code=500, detail=f"ดึงข้อมูลไม่สำเร็จ: {e}")


def overlay(site: config.Site, image_id: str, kind: str) -> dict:
    try:
        url = gee_client.make_overlay(site, image_id, kind)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        log.exception("overlay failed [%s]", site.slug)
        raise HTTPException(status_code=500, detail=f"สร้างภาพไม่สำเร็จ: {e}")
    return {"url": url, "bbox": config.aoi_bbox(site)}


def timeseries(site: config.Site) -> list[dict]:
    """ค่าดัชนีที่ตำแหน่งทุ่น เรียงตามเวลา (ใช้จับคู่กับค่าทุ่นตอนเทรน RF)"""
    rows = [
        {"datetime": s["datetime"], **s["buoy"], **estimates.for_buoy(s["buoy"])}
        for s in gee_client.load_store(site).get("scenes", [])
        if s.get("buoy_has_data")
    ]
    return sorted(rows, key=lambda r: r["datetime"])


def aoi(site: config.Site) -> dict:
    """ขอบเขตแหล่งน้ำ (GeoJSON) สำหรับวาดบนแผนที่"""
    return {
        "name": config.aoi_name(site),
        "bbox": config.aoi_bbox(site),
        "geometry": config.aoi_geometry_dict(site),
        "provisional": config.aoi_provisional(site),
    }


KIND = Query("ndti", pattern="^(ndti|ndci|turb|chla|truecolor|lst)$")
SITE = Path(..., pattern=config.SITE_PATTERN, description="ชื่อพื้นที่: " + " / ".join(config.SITES))

router = APIRouter(prefix="/api/{site}")


@router.get("", summary="ข้อมูลพื้นที่")
def r_site(site: str = SITE):
    return site_info(config.get_site(site))


@router.get("/aoi")
def r_aoi(site: str = SITE):
    return aoi(config.get_site(site))


@router.get("/satellite/scenes")
def r_scenes(site: str = SITE):
    return scenes(config.get_site(site))


@router.post("/satellite/refresh")
def r_refresh(site: str = SITE):
    return refresh(config.get_site(site))


@router.get("/satellite/overlay/{image_id}")
def r_overlay(image_id: str, site: str = SITE, kind: str = KIND):
    return overlay(config.get_site(site), image_id, kind)


@router.get("/satellite/calibration")
def r_calibration(site: str = SITE):
    """สถานะการปรับเทียบดาวเทียมกับทุ่น: จำนวนคู่ข้อมูล, a/b, RMSE/MAE/R²"""
    return sensors.summary(config.get_site(site))


@router.get("/satellite/landsat")
def r_landsat(site: str = SITE):
    """ภาพ Landsat 8/9 ในรูปแบบเดียวกับ scenes (เลือกดูบนแถบวันที่ได้)
    buoy.TEMP = อุณหภูมิผิวน้ำที่จุดทุ่น (°C) · sensors: อุณหภูมิ/DO อิ่มตัวจากภาพนี้ + ความขุ่นจาก Sentinel-2 ที่ใกล้ที่สุด"""
    return landsat_scenes(config.get_site(site))


@router.get("/satellite/timeseries")
def r_timeseries(site: str = SITE):
    return timeseries(config.get_site(site))


# ---------- ทั่วไป ----------
@app.get("/api/health")
def health():
    return {"status": "ok", "gee_project_set": bool(config.GEE_PROJECT), "sites": list(config.SITES)}


@app.get("/api/sites")
def sites():
    return [site_info(s) for s in config.SITES.values()]


# ที่อยู่เดิม (ไม่มีชื่อพื้นที่) = botanic — ให้หน้า static/index.html และสคริปต์เก่ายังใช้ได้
_default = config.get_site()


@app.get("/api/aoi", include_in_schema=False)
def legacy_aoi():
    return aoi(_default)


@app.get("/api/satellite/scenes", include_in_schema=False)
def legacy_scenes():
    return scenes(_default)


@app.post("/api/satellite/refresh", include_in_schema=False)
def legacy_refresh():
    return refresh(_default)


@app.get("/api/satellite/overlay/{image_id}", include_in_schema=False)
def legacy_overlay(image_id: str, kind: str = KIND):
    return overlay(_default, image_id, kind)


@app.get("/api/satellite/timeseries", include_in_schema=False)
def legacy_timeseries():
    return timeseries(_default)


# ลงทะเบียนหลังเส้นทางเดิม เพื่อไม่ให้ /api/{site} ไปจับ /api/sites, /api/health, /api/aoi
app.include_router(router)


@app.get("/")
def index():
    return FileResponse(config.STATIC_DIR / "index.html")
