"""ปรับเทียบค่าดาวเทียมกับค่าจากทุ่น แล้วบันทึก data/<site>/calibration.json

ขั้นตอน (ตามเอกสารสูตร ตารางที่ 3–4 และข้อกำหนดการจับคู่):
  1. จับคู่ (matchup): ภาพที่มีค่าที่จุดทุ่น (เฉลี่ยรัศมี 15 ม. ≈ 3×3 พิกเซล)
     กับค่าเฉลี่ยของทุ่นภายใน ±3 ชม. จากเวลาดาวเทียมผ่าน (Bailey & Werdell 2006)
  2. ความขุ่น: y_ทุ่น = a + b·x_ดาวเทียม (กำลังสองน้อยที่สุด) — x = ความขุ่นจากสูตร Dogliotti
     อุณหภูมิ: y_ทุ่น = a + b·T_Landsat (จับคู่กับเวลาที่ Landsat ผ่าน ±3 ชม.)
  3. DO, pH, TDS: Random Forest (Breiman 2001) เมื่อมีคู่ข้อมูล ≥ 10 คู่
     ประเมินด้วย cross-validation → RMSE, MAE, R² (Chai & Draxler 2014)

ไฟล์ค่าทุ่น (CSV, UTF-8): คอลัมน์ datetime + ค่าใดก็ได้ใน temp, ph, do, turbidity, tds
  datetime เป็นเวลาไทย (2026-03-01 10:30) หรือ ISO มีโซนเวลา (2026-03-01T03:30:00Z)

รัน (จากโฟลเดอร์ backend):
    python -m scripts.calibrate --site botanic --csv data/buoy_botanic.csv
    python -m scripts.calibrate --site botanic --csv data/buoy_botanic.csv --window 2
ต้องใช้ scikit-learn สำหรับ RF:  pip install scikit-learn joblib
"""
import argparse
import csv
import datetime as dt
import json
import statistics

from app import config, estimates, gee_client, sensors

BKK = dt.timezone(dt.timedelta(hours=7))
KEYS = sensors.SENSOR_KEYS


def parse_time(s: str) -> dt.datetime:
    s = s.strip().replace("Z", "+00:00").replace(" ", "T", 1)
    t = dt.datetime.fromisoformat(s)
    if t.tzinfo is None:
        t = t.replace(tzinfo=BKK)
    return t.astimezone(BKK)


def read_buoy(path: str) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            try:
                t = parse_time(r["datetime"])
            except Exception:
                continue
            vals = {}
            for k in KEYS:
                try:
                    vals[k] = float(r[k]) if r.get(k, "").strip() != "" else None
                except ValueError:
                    vals[k] = None
            rows.append({"t": t, **vals})
    rows.sort(key=lambda r: r["t"])
    return rows


def matchups(site, buoy: list[dict], window_h: float) -> list[dict]:
    pairs = []
    for s in gee_client.load_store(site).get("scenes", []):
        if not s.get("buoy_has_data"):
            continue
        t0 = dt.datetime.fromisoformat(s["datetime"]).replace(tzinfo=BKK)
        near = [r for r in buoy if abs((r["t"] - t0).total_seconds()) <= window_h * 3600]
        if not near:
            continue
        y = {}
        for k in KEYS:
            v = [r[k] for r in near if r[k] is not None]
            y[k] = statistics.fmean(v) if v else None
        pairs.append({"datetime": s["datetime"], "image_id": s["image_id"], "n_buoy": len(near),
                      **sensors.features(s), **{f"buoy_{k}": y[k] for k in KEYS}})
    return pairs


def fit_rf(pairs: list[dict], key: str, site, seed: int = 42) -> dict | None:
    rows = [p for p in pairs if p[f"buoy_{key}"] is not None
            and all(p.get(f) is not None for f in sensors.RF_FEATURES)]
    if len(rows) < sensors.MIN_PAIRS:
        print(f"  {key}: มี {len(rows)} คู่ ไม่ถึง {sensors.MIN_PAIRS} — ข้าม RF")
        return None
    try:
        import joblib
        from sklearn.ensemble import RandomForestRegressor
        from sklearn.model_selection import KFold, cross_val_predict
    except ImportError:
        print("  ไม่มี scikit-learn — ติดตั้งด้วย: pip install scikit-learn joblib")
        return None
    X = [[p[f] for f in sensors.RF_FEATURES] for p in rows]
    y = [p[f"buoy_{key}"] for p in rows]
    rf = RandomForestRegressor(n_estimators=300, min_samples_leaf=2, random_state=seed)
    k = min(5, len(rows))
    pred = cross_val_predict(rf, X, y, cv=KFold(k, shuffle=True, random_state=seed))
    m = estimates.metrics(y, list(pred))
    rf.fit(X, y)
    (site.data_dir / "models").mkdir(parents=True, exist_ok=True)
    rel = f"models/{key}.joblib"
    joblib.dump(rf, site.data_dir / rel)
    print(f"  {key}: RF {len(rows)} คู่  CV RMSE {m['rmse']:.3f}  MAE {m['mae']:.3f}  R² {m['r2'] if m['r2'] is None else round(m['r2'], 3)}")
    return {"file": rel, "features": sensors.RF_FEATURES, "n": len(rows), "cv_folds": k, **m}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--site", default=config.DEFAULT_SITE, choices=list(config.SITES))
    ap.add_argument("--csv", required=True, help="ไฟล์ค่าทุ่น")
    ap.add_argument("--window", type=float, default=3.0, help="ช่วงเวลาจับคู่ ± ชั่วโมง")
    a = ap.parse_args()
    site = config.get_site(a.site)

    buoy = read_buoy(a.csv)
    print(f"[{site.slug}] ค่าทุ่น {len(buoy)} แถว")
    pairs = matchups(site, buoy, a.window)
    print(f"จับคู่กับภาพดาวเทียมได้ {len(pairs)} คู่ (±{a.window} ชม.)")

    out_csv = site.data_dir / "matchups.csv"
    if pairs:
        with open(out_csv, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=list(pairs[0]))
            w.writeheader()
            w.writerows(pairs)
        print(f"บันทึกคู่ข้อมูล {out_csv}")

    linear = {}
    tp = [(p["T"], p["buoy_turbidity"]) for p in pairs if p["T"] is not None and p["buoy_turbidity"] is not None]
    if len(tp) >= 3:
        fit = estimates.fit_linear([x for x, _ in tp], [y for _, y in tp])
        linear["turbidity"] = fit
        print(f"  turbidity: y = {fit['a']:.3f} + {fit['b']:.3f}·x  ({fit['n']} คู่, R² {fit['r2']})")
    else:
        print(f"  turbidity: มี {len(tp)} คู่ ต้องอย่างน้อย 3 — ยังไม่ปรับเทียบ")

    tt = []
    for x in gee_client.load_store(site).get("landsat", []):
        if not x.get("has_data"):
            continue
        t0 = dt.datetime.fromisoformat(x["datetime"]).replace(tzinfo=BKK)
        v = [r["temp"] for r in buoy if r["temp"] is not None and abs((r["t"] - t0).total_seconds()) <= a.window * 3600]
        if v:
            tt.append((x["temp_c"], statistics.fmean(v)))
    if len(tt) >= 3:
        fit = estimates.fit_linear([x for x, _ in tt], [y for _, y in tt])
        linear["temp"] = fit
        print(f"  temp: y = {fit['a']:.3f} + {fit['b']:.3f}·T_Landsat  ({fit['n']} คู่, R² {fit['r2']})")
    else:
        print(f"  temp: คู่ Landsat–ทุ่น {len(tt)} คู่ ต้องอย่างน้อย 3 — ยังไม่ปรับเทียบ")

    models = {}
    for key in ("do", "ph", "tds"):
        m = fit_rf(pairs, key, site)
        if m:
            models[key] = m

    cal = {"updated_at": dt.datetime.now(BKK).isoformat(timespec="seconds"), "pairs": len(pairs),
           "window_hours": a.window, "linear": linear, "models": models}
    sensors.calibration_path(site).write_text(json.dumps(cal, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\nบันทึก {sensors.calibration_path(site)} — รีเฟรชหน้าเว็บได้เลย")


if __name__ == "__main__":
    main()
