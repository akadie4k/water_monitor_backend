"""นับว่าภาพ Sentinel-2 ย้อนหลังใช้ได้กี่วัน เมื่อต้องเห็น "ทุกพื้นที่" พร้อมกัน

ต่อวันที่: ดูค่า Cloud Score+ (cs_cdf) และ NDWI ที่จุดทุ่นของแต่ละพื้นที่ (รัศมี 15 ม.)
"เห็น" = cs_cdf >= CS_THRESHOLD และเป็นน้ำ (NDWI > NDWI_MIN)
วันเดียวกันมีหลายไทล์ (ศูนย์การแพทย์อยู่รอยต่อ T47PNK/T47PPK) นับเป็นวันเดียว ใช้ไทล์ที่เห็นดีกว่า

รัน (จากโฟลเดอร์ backend):
    python -m scripts.common_coverage                     # ตั้งแต่ 2017 ถึงวันนี้
    python -m scripts.common_coverage --start 2019-01-01
    python -m scripts.common_coverage --csv data/common_coverage.csv
"""
import argparse
import collections
import csv
import datetime as dt

import ee

from app import config, gee_client


def year_rows(start: str, end: str, sites: list) -> list[dict]:
    pts = {s.slug: ee.Geometry.Point([s.buoy_lon, s.buoy_lat]).buffer(15) for s in sites}
    region = ee.Geometry.MultiPoint([[s.buoy_lon, s.buoy_lat] for s in sites])
    col = (ee.ImageCollection(gee_client.S2_COLLECTION).filterBounds(region).filterDate(start, end)
           .linkCollection(ee.ImageCollection(gee_client.CSP_COLLECTION), ["cs_cdf"]))

    def per_image(img):
        img = ee.Image(img)
        ndwi = img.select(["B3", "B8"]).multiply(0.0001).normalizedDifference(["B3", "B8"]).rename("ndwi")
        stack = img.select("cs_cdf").addBands(ndwi)
        props = {"date": ee.Date(img.get("system:time_start")).format("YYYY-MM-dd", "Asia/Bangkok"),
                 "tile": img.get("MGRS_TILE")}
        for slug, g in pts.items():
            v = stack.reduceRegion(ee.Reducer.mean(), g, 10, maxPixels=1e6)
            props[f"{slug}_cs"] = v.get("cs_cdf")
            props[f"{slug}_ndwi"] = v.get("ndwi")
        return ee.Feature(None, props)

    return [f["properties"] for f in ee.FeatureCollection(col.map(per_image)).getInfo()["features"]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2017-03-28")
    ap.add_argument("--end", default=(dt.date.today() + dt.timedelta(days=1)).isoformat())
    ap.add_argument("--sites", nargs="+", default=list(config.SITES), choices=list(config.SITES))
    ap.add_argument("--csv", help="บันทึกผลรายวันเป็น CSV")
    a = ap.parse_args()

    gee_client.init()
    sites = [config.get_site(s) for s in a.sites]

    rows = []
    y0, y1 = int(a.start[:4]), int(a.end[:4])
    for y in range(y0, y1 + 1):  # ดึงทีละปี กัน getInfo ใหญ่เกิน/timeout
        s = max(a.start, f"{y}-01-01")
        e = min(a.end, f"{y + 1}-01-01")
        if s >= e:
            continue
        got = year_rows(s, e, sites)
        print(f"  {y}: {len(got)} ภาพ")
        rows += got

    def seen(r, slug):
        cs, nd = r.get(f"{slug}_cs"), r.get(f"{slug}_ndwi")
        return cs is not None and nd is not None and cs >= config.CS_THRESHOLD and nd > config.NDWI_MIN

    # รวมเป็นรายวัน: แต่ละพื้นที่ถือว่าเห็นถ้าไทล์ใดไทล์หนึ่งเห็น
    days = collections.OrderedDict()
    for r in sorted(rows, key=lambda r: r["date"]):
        d = days.setdefault(r["date"], {s.slug: False for s in sites} | {"has": set()})
        for s in sites:
            if r.get(f"{s.slug}_cs") is not None:
                d["has"].add(s.slug)
            d[s.slug] = d[s.slug] or seen(r, s.slug)

    names = [s.slug for s in sites]
    covered = [d for d, v in days.items() if all(n in v["has"] for n in names)]
    both = [d for d, v in days.items() if all(v[n] for n in names)]
    print()
    print(f"มีภาพครอบทุกจุด: {len(covered)} วัน  ตั้งแต่ {covered[0] if covered else '-'} ถึง {covered[-1] if covered else '-'}")
    for n in names:
        first = next((d for d, v in days.items() if v[n]), "-")
        print(f"  เห็น {n}: {sum(v[n] for v in days.values())} วัน (วันแรกที่เห็น {first})")
    print(f"เห็นพร้อมกันทุกจุด: {len(both)} วัน  วันแรก {both[0] if both else '-'}")

    print("\nรายปี (วันที่มีภาพ / เห็นทุกจุด)")
    per_year = collections.Counter(d[:4] for d in covered)
    per_year_both = collections.Counter(d[:4] for d in both)
    for y in sorted(per_year):
        print(f"  {y}: {per_year[y]:3d} / {per_year_both[y]:3d}")
    print("\nรายเดือน รวมทุกปี (เห็นทุกจุด) — ดูว่าฤดูไหนได้ภาพ")
    per_month = collections.Counter(int(d[5:7]) for d in both)
    print("  " + "  ".join(f"{m:02d}:{per_month[m]}" for m in range(1, 13)))

    if a.csv:
        with open(a.csv, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(["date"] + [f"seen_{n}" for n in names] + ["seen_all"])
            for d, v in days.items():
                w.writerow([d] + [int(v[n]) for n in names] + [int(all(v[n] for n in names))])
        print(f"\nบันทึก {a.csv}")


if __name__ == "__main__":
    main()
