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
