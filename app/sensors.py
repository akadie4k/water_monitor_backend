"""ค่าประมาณ "เซนเซอร์ 5 ตัว" ของทุ่น (อุณหภูมิ, pH, DO, ความขุ่น, TDS) จากภาพดาวเทียม

อ้างอิงเอกสาร "สูตรที่ใช้แปลงข้อมูลภาพถ่ายดาวเทียมเป็นค่าคุณภาพน้ำ" ตารางที่ 3
  ความขุ่น  Dogliotti et al. (2015) → ปรับเทียบด้วย y = a + b·x เมื่อมีคู่ข้อมูลกับทุ่น
  อุณหภูมิ  Landsat 8/9 ST_B10 (ยังไม่ดึง Landsat → สถานะรอ)
  DO        DO อิ่มตัวจากอุณหภูมิ (Benson & Krause 1984) = เพดาน · DO จริงต้องใช้ Random Forest
  pH, TDS   ไม่มีผลต่อแสง → Random Forest ที่เทรนกับค่าทุ่นของแหล่งน้ำนี้เท่านั้น

ไฟล์ปรับเทียบต่อพื้นที่: data/<site>/calibration.json (สร้างด้วย scripts/calibrate.py)
"""
from __future__ import annotations

import datetime as dt
import json
import logging
import math
from functools import lru_cache
from pathlib import Path

from . import config, estimates

log = logging.getLogger(__name__)

SENSOR_KEYS = ("temp", "ph", "do", "turbidity", "tds")
UNITS = {"temp": "°C", "ph": "", "do": "mg/L", "turbidity": "FNU", "tds": "mg/L"}
DIGITS = {"temp": 1, "ph": 2, "do": 2, "turbidity": 1, "tds": 0}
# ข้อมูลขาเข้าของ Random Forest (ตามเอกสาร: ρB2…ρB8A, NDCI, T, Tw, DOY — Tw ใส่เมื่อมี Landsat)
# ชุดใหม่ (15 ธ.ค. 2026): แบนด์ S2 ครบ 10 แบนด์ + ดัชนี — แนว Shi et al. 2024 (แบนด์ตรง) + Beal et al. 2024 (red-edge/NDCI)
RF_FEATURES = ["B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B11", "B12", "NDCI", "NDTI", "T", "DOY"]
# RF แหล่งที่สอง: Landsat 8/9 OLI (ไม่มีแบนด์ red-edge จึงไม่มี NDCI) + อุณหภูมิน้ำ Tw จากแบนด์ความร้อนภาพเดียวกัน
LANDSAT_RF_FEATURES = ["SR_B1", "SR_B2", "SR_B3", "SR_B4", "SR_B5", "SR_B6", "SR_B7", "NDTI", "Tw", "DOY"]
MIN_PAIRS = 10  # คู่ข้อมูลขั้นต่ำก่อนเทรน RF
# เกณฑ์ก่อน "แสดง" ค่าจาก RF บนหน้าเว็บ (pH/TDS/DO ไม่มีผลต่อแสงโดยตรง ความสัมพันธ์อาจอ่อน)
SHOW_MIN_PAIRS = 20
SHOW_MIN_R2 = 0.5


def calibration_path(site: config.Site) -> Path:
    return site.data_dir / "calibration.json"


def load_calibration(site: config.Site) -> dict:
    p = calibration_path(site)
    if not p.exists():
        return {}
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception as e:  # ไฟล์เสียไม่ควรทำให้หน้าเว็บล่ม
        log.warning("[%s] อ่าน calibration.json ไม่ได้: %s", site.slug, e)
        return {}


@lru_cache(maxsize=16)
def _load_model(path: str, mtime: float):
    import joblib  # มีเมื่อติดตั้ง scikit-learn แล้ว
    return joblib.load(path)


def _model(site: config.Site, cal: dict, key: str):
    m = (cal.get("models") or {}).get(key)
    if not m:
        return None, None
    p = site.data_dir / m["file"]
    if not p.exists():
        return None, None
    try:
        return _load_model(str(p), p.stat().st_mtime), m
    except Exception as e:
        log.warning("[%s] โหลดโมเดล %s ไม่ได้: %s", site.slug, key, e)
        return None, None


def features(scene: dict) -> dict:
    """ข้อมูลขาเข้าของโมเดลจากค่าที่จุดทุ่น (None ถ้าเมฆบัง)"""
    b = scene.get("buoy") or {}
    t = estimates.turbidity_fnu(b.get("B4"), b.get("B8A"))
    day = dt.date.fromisoformat(scene["datetime"][:10])
    keys = ("B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B11", "B12", "NDCI", "NDTI")
    return {**{k: b.get(k) for k in keys}, "T": t, "DOY": day.timetuple().tm_yday}


def landsat_features(x: dict) -> dict:
    """ข้อมูลขาเข้าของโมเดล Landsat จากค่าที่จุดทุ่น (None ถ้าเมฆบัง / ไม่มีอุณหภูมิ)"""
    sr = x.get("sr") or {}
    day = dt.date.fromisoformat(x["datetime"][:10])
    tw = x.get("temp_c") if landsat_qc(x) is None else None
    return {**{k: sr.get(k) for k in LANDSAT_RF_FEATURES[:8]}, "Tw": tw, "DOY": day.timetuple().tm_yday}


def landsat_rf(site: config.Site, x: dict, cal: dict | None = None) -> dict:
    """DO / pH / TDS จาก RF ที่เทรนด้วยภาพ Landsat (เฉพาะโมเดลที่ผ่านเกณฑ์และมีข้อมูลครบ)"""
    cal = cal if cal is not None else load_calibration(site)
    lcal = {"models": cal.get("models_landsat") or {}}
    if not lcal["models"] or not x.get("sr_has_data"):
        return {}
    f = landsat_features(x)
    out = {}
    for key in ("do", "ph", "tds"):
        model, meta = _model(site, lcal, key)
        if model is None or not passes_gate(meta):
            continue
        row = [f.get(k) for k in meta.get("features", LANDSAT_RF_FEATURES)]
        if all(v is not None for v in row):
            out[key] = {"value": _round(key, float(model.predict([row])[0])), "unit": UNITS[key],
                        "status": "model", "method": "rf_landsat",
                        "fit": _fit(meta)}
    return out


# ค่าความแม่นยำที่ส่งให้หน้าเว็บพร้อมค่าทำนาย
FIT_KEYS = ("n", "rmse", "mae", "r2", "algo", "r2_std", "baseline_rmse", "holdout", "cv")


def _fit(meta: dict) -> dict:
    return {k: meta.get(k) for k in FIT_KEYS}


def _round(key: str, v: float | None) -> float | None:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return None
    return round(v, DIGITS[key])


def _pending(key: str, needs: str, note: str, method: str) -> dict:
    return {"value": None, "unit": UNITS[key], "status": "pending", "needs": needs, "method": method, "note": note}


LANDSAT_MAX_DAYS = 3  # ใช้อุณหภูมิ Landsat ที่ห่างจากภาพ Sentinel-2 ไม่เกินกี่วัน


# ตรวจความสมเหตุสมผลของอุณหภูมิ Landsat (น้ำผิวดินเขตร้อน) — นอกช่วงนี้มักเป็นเมฆบาง/ไอน้ำที่ QA ตัดไม่หมด
LANDSAT_TEMP_RANGE = (20.0, 38.0)
LANDSAT_MIN_PX = 3


def landsat_qc(x: dict) -> str | None:
    """คืนเหตุผลถ้าค่าใช้ไม่ได้, None ถ้าใช้ได้"""
    if not x.get("has_data") or x.get("temp_c") is None:
        return "เมฆบังจุดทุ่นในภาพ Landsat นี้"
    lo, hi = LANDSAT_TEMP_RANGE
    if not lo <= x["temp_c"] <= hi:
        return f"อุณหภูมิ {x['temp_c']:.1f} °C ผิดปกติ (นอกช่วง {lo:.0f}–{hi:.0f} °C) น่าจะเป็นเมฆบาง"
    if (x.get("n_px") or 0) < LANDSAT_MIN_PX:
        return f"พิกเซลน้ำรอบทุ่นไม่ถึง {LANDSAT_MIN_PX} พิกเซล"
    return None


def nearest_landsat(scene: dict, landsat: list[dict], max_days: int = LANDSAT_MAX_DAYS) -> dict | None:
    """ภาพ Landsat ที่มีอุณหภูมิที่จุดทุ่นและใกล้วันที่ภาพ Sentinel-2 ที่สุด"""
    best, best_dt = None, None
    for x in landsat:
        if landsat_qc(x):
            continue
        d = abs(x["time_ms"] - scene["time_ms"]) / 86_400_000
        if d <= max_days and (best_dt is None or d < best_dt):
            best, best_dt = x, d
    if best is None:
        return None
    return {"temp_c": best["temp_c"], "date": best["datetime"], "days_apart": round(best_dt, 1),
            "spacecraft": best.get("spacecraft"), "unc_k": best.get("temp_unc_k"), "image_id": best["image_id"]}


def passes_gate(meta: dict | None) -> bool:
    """แสดงค่า RF เมื่อ cross-validation ผ่านเกณฑ์เท่านั้น"""
    if not meta:
        return False
    r2 = meta.get("r2")
    return (meta.get("n") or 0) >= SHOW_MIN_PAIRS and r2 is not None and r2 >= SHOW_MIN_R2


def estimate(site: config.Site, scene: dict, cal: dict | None = None, temp_c: float | None = None,
             landsat: dict | None = None) -> dict:
    """ค่าประมาณ 5 ค่าที่จุดทุ่นของภาพหนึ่ง

    status: calibrated = ปรับเทียบกับทุ่นแล้ว · estimated = สูตรงานวิจัย ยังไม่ปรับเทียบ
            model = Random Forest · pending = ยังคำนวณไม่ได้ (ดู needs)
    temp_c: อุณหภูมิน้ำที่รู้จากแหล่งอื่น · landsat: ผลของ nearest_landsat() (ใช้เมื่อไม่ส่ง temp_c)
    """
    if temp_c is None and landsat:
        temp_c = landsat["temp_c"]
    cal = cal if cal is not None else load_calibration(site)
    has_px = bool(scene.get("buoy_has_data"))
    x = features(scene) if has_px else None
    out: dict[str, dict] = {}

    # ---- ความขุ่น ----
    if not has_px:
        out["turbidity"] = _pending("turbidity", "cloud", "เมฆบังจุดทุ่นในภาพนี้", "dogliotti")
    else:
        lin = (cal.get("linear") or {}).get("turbidity")
        v = estimates.apply_linear(x["T"], lin)
        out["turbidity"] = {
            "value": _round("turbidity", None if v is None else max(0.0, v)),
            "unit": UNITS["turbidity"],
            "status": "calibrated" if lin else "estimated",
            "method": "dogliotti",
            "raw": _round("turbidity", x["T"]),
            "fit": lin,
        }

    # ---- อุณหภูมิ ----
    if temp_c is not None:
        lin = (cal.get("linear") or {}).get("temp")
        out["temp"] = {"value": _round("temp", estimates.apply_linear(temp_c, lin)), "unit": UNITS["temp"],
                       "status": "calibrated" if lin else "estimated", "method": "landsat_st", "fit": lin,
                       "raw": _round("temp", temp_c), "landsat": landsat}
    else:
        out["temp"] = _pending("temp", "landsat",
                               f"ไม่มีภาพ Landsat 8/9 ที่เห็นจุดทุ่นภายใน ±{LANDSAT_MAX_DAYS} วันจากภาพนี้", "landsat_st")

    # ---- DO, pH, TDS (Random Forest) ----
    for key in ("do", "ph", "tds"):
        model, meta = _model(site, cal, key)
        if model is not None and not passes_gate(meta):
            r2 = meta.get("r2")
            out[key] = _pending(key, "quality",
                                f"โมเดลยังไม่ผ่านเกณฑ์ (R² {'–' if r2 is None else round(r2, 2)} จาก {meta.get('n', 0)} คู่ "
                                f"ต้อง R² ≥ {SHOW_MIN_R2} และ ≥ {SHOW_MIN_PAIRS} คู่)", "rf")
            out[key]["fit"] = _fit(meta)
            continue
        if model is not None and has_px:
            feats = meta.get("features", RF_FEATURES)
            row = [x.get(f) for f in feats]
            if all(v is not None for v in row):
                out[key] = {"value": _round(key, float(model.predict([row])[0])), "unit": UNITS[key],
                            "status": "model", "method": "rf", "fit": _fit(meta)}
                continue
        if not has_px and model is not None:
            out[key] = _pending(key, "cloud", "เมฆบังจุดทุ่นในภาพนี้", "rf")
        else:
            n = cal.get("pairs_model", cal.get("pairs")) or 0
            out[key] = _pending(key, "buoy",
                                f"ต้องมีคู่ข้อมูลดาวเทียม–ทุ่นอย่างน้อย {MIN_PAIRS} คู่ (ตอนนี้มี {n})", "rf")

    # DO อิ่มตัว: แนบไว้เมื่อรู้อุณหภูมิ (เพดาน ไม่ใช่ค่าจริง)
    sat = estimates.do_sat_mgl(out["temp"]["value"]) if out["temp"]["value"] is not None else None
    out["do"]["do_sat"] = None if sat is None else round(sat, 2)
    return out


def summary(site: config.Site) -> dict:
    """สถานะการปรับเทียบของพื้นที่ (ใช้แสดงบนหน้าเว็บ)"""
    cal = load_calibration(site)
    return {
        "site": site.slug,
        "pairs": cal.get("pairs", 0),
        "updated_at": cal.get("updated_at"),
        "window_hours": cal.get("window_hours", 3),
        "linear": cal.get("linear") or {},
        # คู่ที่ใช้เทรน DO/pH/TDS (ช่วงจับคู่แคบกว่า pairs)
        "pairs_model": cal.get("pairs_model", cal.get("pairs", 0)),
        "window_model_hours": cal.get("window_model_hours", 0.5),
        "models": {k: {**_fit(v), "features": v.get("features")} for k, v in (cal.get("models") or {}).items()},
        "models_landsat": {k: {**_fit(v), "features": v.get("features")}
                           for k, v in (cal.get("models_landsat") or {}).items()},
        "pairs_landsat": cal.get("pairs_landsat", 0),
        "min_pairs": MIN_PAIRS,
        "gate": {"min_pairs": SHOW_MIN_PAIRS, "min_r2": SHOW_MIN_R2},
    }
