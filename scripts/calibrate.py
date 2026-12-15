"""ปรับเทียบค่าดาวเทียมกับค่าจากทุ่น แล้วบันทึก data/<site>/calibration.json

ขั้นตอน (ตามเอกสารสูตร ตารางที่ 3–4 และข้อกำหนดการจับคู่):
  1. จับคู่ (matchup): ภาพที่มีค่าที่จุดทุ่น (เฉลี่ยรัศมี 15 ม. ≈ 3×3 พิกเซล)
     กับค่าเฉลี่ยของทุ่นภายใน ±3 ชม. จากเวลาดาวเทียมผ่าน (Bailey & Werdell 2006)
  2. ความขุ่น: y_ทุ่น = a + b·x_ดาวเทียม (กำลังสองน้อยที่สุด) — x = ความขุ่นจากสูตร Dogliotti
     อุณหภูมิ: y_ทุ่น = a + b·T_Landsat (จับคู่กับเวลาที่ Landsat ผ่าน ±3 ชม.)
  3. DO, pH, TDS (≥ 10 คู่, จับคู่ ±30 นาที): เทียบ Random Forest / Extra Trees / Gradient Boosting
     (แนว Shi et al. 2024) ด้วย CV แบ่งตามเดือน รันซ้ำ 5 seed ดูความเสถียร เทียบ baseline ค่าเฉลี่ย
     เลือกตัวที่ RMSE ต่ำสุด · มี ≥ 30 คู่ → ทดสอบอิสระกับ 20% ล่าสุด (แนว Fishpond 2025)
  4. RF แหล่งที่สอง: Landsat 8/9 SR_B1–SR_B7 + NDTI + Tw + DOY (จับคู่กับเวลาที่ Landsat ผ่าน)
     → models_landsat ใน calibration.json · คู่ข้อมูลที่ data/<site>/landsat_matchups.csv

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


def landsat_matchups(site, buoy: list[dict], window_h: float) -> list[dict]:
    pairs = []
    for x in gee_client.load_store(site).get("landsat", []):
        if not x.get("sr_has_data"):
            continue
        t0 = dt.datetime.fromisoformat(x["datetime"]).replace(tzinfo=BKK)
        near = [r for r in buoy if abs((r["t"] - t0).total_seconds()) <= window_h * 3600]
        if not near:
            continue
        y = {}
        for k in KEYS:
            v = [r[k] for r in near if r[k] is not None]
            y[k] = statistics.fmean(v) if v else None
        pairs.append({"datetime": x["datetime"], "image_id": gee_client.clean_landsat_id(x["image_id"]),
                      "n_buoy": len(near), **sensors.landsat_features(x), **{f"buoy_{k}": y[k] for k in KEYS}})
    return pairs


def write_csv(path, pairs: list[dict]) -> None:
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(pairs[0]))
        w.writeheader()
        w.writerows(pairs)
    print(f"บันทึกคู่ข้อมูล {path}")


# โมเดลที่เทียบ (แนว Shi et al. 2024: RF / Extra Trees / Gradient Boosting ทำได้ดีที่สุด)
ALGOS = ("rf", "et", "gbr")
REPEATS = 5          # รัน CV ซ้ำด้วย seed ต่างกัน เพื่อดูความเสถียร (แนว Friedman rank ของ Shi 2024)
HOLDOUT_FRAC = 0.2   # เก็บข้อมูลช่วงหลังสุดไว้ทดสอบอิสระ (แนว Fishpond 2025)
HOLDOUT_MIN_N = 30   # ทำ holdout เมื่อมีคู่ข้อมูลอย่างน้อยเท่านี้


def _make(algo: str, seed: int):
    from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor, RandomForestRegressor
    if algo == "rf":
        return RandomForestRegressor(n_estimators=300, min_samples_leaf=2, random_state=seed)
    if algo == "et":
        return ExtraTreesRegressor(n_estimators=300, min_samples_leaf=2, random_state=seed)
    return GradientBoostingRegressor(n_estimators=200, max_depth=3, learning_rate=0.05,
                                     subsample=0.8, random_state=seed)


def _cv(rows: list[dict]):
    """แบ่ง fold ตามเดือน (ข้อมูลเดือนเดียวกันอยู่ fold เดียวกัน) — ถ้ามีไม่ถึง 3 เดือนใช้ KFold สุ่ม"""
    from sklearn.model_selection import GroupKFold, KFold
    groups = [p["datetime"][:7] for p in rows]
    n_groups = len(set(groups))
    if n_groups >= 3:
        k = min(5, n_groups)
        return GroupKFold(n_splits=k), groups, f"month-blocked GroupKFold (k={k}, {n_groups} เดือน)", k
    k = min(5, len(rows))
    return KFold(k, shuffle=True, random_state=0), None, f"KFold สุ่ม (k={k}) — มีข้อมูลไม่ถึง 3 เดือน", k


def _f(v):
    return None if v is None else float(v)


def fit_models(pairs: list[dict], key: str, site, features: list[str] | None = None,
               prefix: str = "") -> dict | None:
    """เทียบ RF / Extra Trees / Gradient Boosting ด้วย CV แบ่งตามเดือน รันซ้ำ REPEATS รอบ
    เลือกตัวที่ RMSE เฉลี่ยต่ำสุด แล้วเทรนใหม่กับข้อมูลทั้งหมดและบันทึก"""
    features = features or sensors.RF_FEATURES
    name = f"{prefix}{key}"
    rows = sorted([p for p in pairs if p[f"buoy_{key}"] is not None
                   and all(p.get(f) is not None for f in features)], key=lambda p: p["datetime"])
    if len(rows) < sensors.MIN_PAIRS:
        print(f"  {name}: มี {len(rows)} คู่ ไม่ถึง {sensors.MIN_PAIRS} — ข้าม")
        return None
    try:
        import statistics as st
        import joblib
        from sklearn.dummy import DummyRegressor
        from sklearn.model_selection import cross_val_predict
    except ImportError:
        print("  ไม่มี scikit-learn — ติดตั้งด้วย: pip install scikit-learn joblib")
        return None

    X = [[p[f] for f in features] for p in rows]
    y = [p[f"buoy_{key}"] for p in rows]
    cv, groups, cv_name, k = _cv(rows)

    # baseline: ทายค่าเฉลี่ยของชุดฝึก — โมเดลต้องชนะค่านี้
    base = estimates.metrics(y, list(cross_val_predict(DummyRegressor(), X, y, cv=cv, groups=groups)))

    compare = {}
    for algo in ALGOS:
        runs = [estimates.metrics(y, list(cross_val_predict(_make(algo, seed), X, y, cv=cv, groups=groups)))
                for seed in range(REPEATS)]
        r2s = [r["r2"] for r in runs if r["r2"] is not None]
        compare[algo] = {
            "r2": _f(st.fmean(r2s)) if r2s else None,
            "r2_std": _f(st.pstdev(r2s)) if len(r2s) > 1 else 0.0,
            "rmse": _f(st.fmean(r["rmse"] for r in runs)),
            "mae": _f(st.fmean(r["mae"] for r in runs)),
        }
    best = min(ALGOS, key=lambda a: compare[a]["rmse"])

    # ทดสอบอิสระ: ฝึกกับข้อมูลช่วงแรก ทดสอบกับช่วงหลังสุด (ไม่ใช้ปรับอะไรทั้งสิ้น)
    holdout = None
    if len(rows) >= HOLDOUT_MIN_N:
        cut = int(len(rows) * (1 - HOLDOUT_FRAC))
        m = _make(best, 0).fit(X[:cut], y[:cut])
        hm = estimates.metrics(y[cut:], list(m.predict(X[cut:])))
        holdout = {"n": len(rows) - cut, "from": rows[cut]["datetime"], **{k2: _f(v) for k2, v in hm.items()}}

    final = _make(best, 0).fit(X, y)
    (site.data_dir / "models").mkdir(parents=True, exist_ok=True)
    rel = f"models/{name}.joblib"
    joblib.dump(final, site.data_dir / rel)

    fmt = lambda v: "–" if v is None else f"{v:.3f}"
    print(f"  {name}: {len(rows)} คู่ · {cv_name} · รันซ้ำ {REPEATS} รอบ")
    print(f"     baseline (ค่าเฉลี่ย)  RMSE {fmt(base['rmse'])}")
    for a in ALGOS:
        c = compare[a]
        mark = "  ← เลือก" if a == best else ""
        print(f"     {a:4s} R² {fmt(c['r2'])} ±{fmt(c['r2_std'])}  RMSE {fmt(c['rmse'])}  MAE {fmt(c['mae'])}{mark}")
    if holdout:
        print(f"     ทดสอบอิสระ {holdout['n']} คู่ล่าสุด (ตั้งแต่ {holdout['from']}): "
              f"R² {fmt(holdout['r2'])}  RMSE {fmt(holdout['rmse'])}")
    if base["rmse"] is not None and compare[best]["rmse"] >= base["rmse"]:
        print("     ⚠ โมเดลยังไม่ชนะ baseline — ยังไม่ควรใช้")

    b = compare[best]
    return {"file": rel, "features": features, "n": len(rows), "algo": best, "cv": cv_name, "cv_folds": k,
            "repeats": REPEATS, "r2": b["r2"], "r2_std": b["r2_std"], "rmse": b["rmse"], "mae": b["mae"],
            "baseline_rmse": _f(base["rmse"]), "compare": compare, "holdout": holdout}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--site", default=config.DEFAULT_SITE, choices=list(config.SITES))
    ap.add_argument("--csv", required=True, help="ไฟล์ค่าทุ่น")
    ap.add_argument("--window", type=float, default=3.0, help="ช่วงจับคู่ ± ชั่วโมง สำหรับความขุ่น/อุณหภูมิ (เปลี่ยนช้า)")
    ap.add_argument("--window-model", type=float, default=0.5,
                    help="ช่วงจับคู่ ± ชั่วโมง สำหรับโมเดล DO/pH/TDS (DO แกว่งเร็ว ค่าเริ่มต้น ±30 นาที)")
    a = ap.parse_args()
    site = config.get_site(a.site)

    buoy = read_buoy(a.csv)
    print(f"[{site.slug}] ค่าทุ่น {len(buoy)} แถว")
    pairs = matchups(site, buoy, a.window)
    print(f"จับคู่กับภาพดาวเทียมได้ {len(pairs)} คู่ (±{a.window} ชม.)")
    mpairs = matchups(site, buoy, a.window_model)
    print(f"คู่ข้อมูลสำหรับโมเดล DO/pH/TDS: {len(mpairs)} คู่ (±{a.window_model} ชม.)")

    if pairs:
        write_csv(site.data_dir / "matchups.csv", pairs)
    lpairs = landsat_matchups(site, buoy, a.window_model)
    print(f"จับคู่กับภาพ Landsat 8/9 (SR_B1–B7) ได้ {len(lpairs)} คู่ (±{a.window_model} ชม.)")
    if lpairs:
        write_csv(site.data_dir / "landsat_matchups.csv", lpairs)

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
    print("โมเดลจาก Sentinel-2:")
    for key in ("do", "ph", "tds"):
        m = fit_models(mpairs, key, site)
        if m:
            models[key] = m

    print("โมเดลจาก Landsat 8/9:")
    models_landsat = {}
    for key in ("do", "ph", "tds"):
        m = fit_models(lpairs, key, site, features=sensors.LANDSAT_RF_FEATURES, prefix="landsat_")
        if m:
            models_landsat[key] = m

    cal = {"updated_at": dt.datetime.now(BKK).isoformat(timespec="seconds"), "pairs": len(pairs),
           "window_hours": a.window, "window_model_hours": a.window_model, "pairs_model": len(mpairs),
           "linear": linear, "models": models,
           "pairs_landsat": len(lpairs), "models_landsat": models_landsat}
    sensors.calibration_path(site).write_text(json.dumps(cal, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\nบันทึก {sensors.calibration_path(site)} — รีเฟรชหน้าเว็บได้เลย")


if __name__ == "__main__":
    main()
