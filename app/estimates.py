"""แปลงค่าจากดาวเทียมเป็นหน่วยจริง "แบบประมาณ" ด้วยสูตรจากงานวิจัย

ยังไม่ได้สอบเทียบกับสระ WBP — ใช้ดูลำดับขนาดและแนวโน้มเท่านั้น
เมื่อมีค่าจากทุ่นแล้ว ให้ใช้ Random Forest ที่เทรนกับข้อมูลจับคู่แทน

ความขุ่น (FNU ≈ NTU): Dogliotti et al. (2015) Remote Sensing of Environment 156:157–168
  T = A·ρ / (1 − ρ/C)
  แบนด์แดง (B4):  A = 228.1,  C = 0.1641   ใช้เมื่อ ρ(B4) < 0.05 (น้ำขุ่นน้อย–ปานกลาง)
  แบนด์ NIR (B8A): A = 3078.9, C = 0.2112   ใช้เมื่อ ρ(B4) > 0.07 (น้ำขุ่นมาก)
  ระหว่าง 0.05–0.07 ถ่วงน้ำหนักเชิงเส้นระหว่างสองสูตร

คลอโรฟิลล์-a (µg/L): Mishra & Mishra (2012) Remote Sensing of Environment 117:394–406
  Chl-a = 14.039 + 86.115·NDCI + 194.325·NDCI²
  สูตรนี้พัฒนาจากน้ำชายฝั่ง/ปากแม่น้ำด้วย MERIS ความคลาดเคลื่อนในสระเล็กอาจสูงมาก

ออกซิเจนละลายน้ำอิ่มตัว (mg/L): Benson & Krause (1984) Limnol. Oceanogr. 29(3):620–632; APHA 4500-O
  ln DO_sat = −139.34411 + 1.575701e5/T − 6.642308e7/T² + 1.243800e10/T³ − 8.621949e11/T⁴  (T เป็นเคลวิน)
  เป็น "เพดาน" ที่น้ำอุณหภูมินั้นรับได้ (น้ำจืด 1 บรรยากาศ) ไม่ใช่ค่า DO จริง

ข้อจำกัด: ใช้ surface reflectance ของ Sentinel-2 L2A (Sen2Cor) แทน water-leaving reflectance
และพิกเซลใกล้ตลิ่งอาจปนแสงจากต้นไม้ (adjacency effect) ทำให้ค่าสูงเกินจริง
"""
from __future__ import annotations

RED = (228.1, 0.1641)
NIR = (3078.9, 0.2112)
RED_LOW, RED_HIGH = 0.05, 0.07
CHLA = (14.039, 86.115, 194.325)


def _single_band(rho: float, a: float, c: float) -> float | None:
    if rho is None or rho >= c:
        return None
    return max(0.0, a * rho / (1 - rho / c))


def turbidity_fnu(b4: float | None, b8a: float | None) -> float | None:
    if b4 is None:
        return None
    t_red = _single_band(b4, *RED)
    t_nir = _single_band(b8a, *NIR) if b8a is not None else None
    if b4 <= RED_LOW or t_nir is None:
        return t_red
    if b4 >= RED_HIGH or t_red is None:
        return t_nir
    w = (b4 - RED_LOW) / (RED_HIGH - RED_LOW)
    return (1 - w) * t_red + w * t_nir


def chla_ugl(ndci: float | None) -> float | None:
    if ndci is None:
        return None
    a, b, c = CHLA
    return max(0.0, a + b * ndci + c * ndci * ndci)


def for_buoy(buoy: dict) -> dict:
    t = turbidity_fnu(buoy.get("B4"), buoy.get("B8A"))
    ch = chla_ugl(buoy.get("NDCI"))
    return {
        "turbidity_fnu": None if t is None else round(t, 1),
        "chla_ugl": None if ch is None else round(ch, 1),
    }


def add_to_scene(scene: dict) -> dict:
    scene["est"] = for_buoy(scene.get("buoy") or {})
    return scene


# ---------- ภาพทั้งแผ่นใน Earth Engine (สูตรเดียวกับด้านบน) ----------
def add_bands(ee, prepared):
    """เพิ่มแบนด์ TURB (FNU) และ CHLA (µg/L) ให้ภาพที่ผ่าน prepare() แล้ว"""
    one = ee.Image(1)
    red = prepared.select("B4")
    nir = prepared.select("B8A")
    t_red = red.multiply(RED[0]).divide(one.subtract(red.divide(RED[1])))
    t_nir = nir.multiply(NIR[0]).divide(one.subtract(nir.divide(NIR[1])))
    w = red.subtract(RED_LOW).divide(RED_HIGH - RED_LOW).clamp(0, 1)
    turb = t_red.multiply(one.subtract(w)).add(t_nir.multiply(w)).max(0).rename("TURB")
    x = prepared.select("NDCI")
    chla = x.multiply(x).multiply(CHLA[2]).add(x.multiply(CHLA[1])).add(CHLA[0]).max(0).rename("CHLA")
    return prepared.addBands([turb, chla])


# ---------- ออกซิเจนอิ่มตัว ----------
def do_sat_mgl(temp_c: float | None) -> float | None:
    """DO อิ่มตัว (mg/L) ของน้ำจืดที่ 1 atm — Benson & Krause (1984)"""
    if temp_c is None or not (0 <= temp_c <= 40):
        return None
    import math
    t = temp_c + 273.15
    ln = (-139.34411 + 1.575701e5 / t - 6.642308e7 / t**2
          + 1.243800e10 / t**3 - 8.621949e11 / t**4)
    return math.exp(ln)


def do_percent_sat(do_mgl: float | None, temp_c: float | None) -> float | None:
    sat = do_sat_mgl(temp_c)
    if do_mgl is None or not sat:
        return None
    return do_mgl / sat * 100


# ---------- ปรับเทียบกับทุ่น: y_ทุ่น = a + b·x_ดาวเทียม (กำลังสองน้อยที่สุด) ----------
def fit_linear(xs: list[float], ys: list[float]) -> dict:
    n = len(xs)
    if n < 3:
        raise ValueError("ต้องมีคู่ข้อมูลอย่างน้อย 3 คู่")
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx == 0:
        raise ValueError("ค่าจากดาวเทียมเท่ากันทุกคู่ หาความชันไม่ได้")
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx
    a = my - b * mx
    pred = [a + b * x for x in xs]
    return {"a": a, "b": b, "n": n, **metrics(ys, pred)}


def apply_linear(x: float | None, cal: dict | None) -> float | None:
    if x is None or not cal:
        return x
    return cal["a"] + cal["b"] * x


# ---------- ตัวชี้วัดความแม่นยำ (Chai & Draxler 2014) ----------
def metrics(y: list[float], yhat: list[float]) -> dict:
    n = len(y)
    if n == 0:
        return {"rmse": None, "mae": None, "r2": None}
    err = [a - b for a, b in zip(y, yhat)]
    rmse = (sum(e * e for e in err) / n) ** 0.5
    mae = sum(abs(e) for e in err) / n
    my = sum(y) / n
    sst = sum((v - my) ** 2 for v in y)
    r2 = 1 - sum(e * e for e in err) / sst if sst > 0 else None
    return {"rmse": rmse, "mae": mae, "r2": r2}
