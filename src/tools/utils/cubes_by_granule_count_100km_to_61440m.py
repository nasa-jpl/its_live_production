#!/usr/bin/env python3
"""Rank new 61440 m ITS_LIVE cubes that overlap old Greenland
(RGI_CODE 5) cubes by granule_count.

Usage:
python3 greenland_cubes_by_granule_count.py \
   OLD_CATALOG.json NEW_CATALOG.json OUT.csv


All overlap tests are done in EPSG:3413 using the 'geometry_epsg'
property (axis-aligned squares), so no reprojection is needed.
"""
#!/usr/bin/env python3
"""Rank new chunk-aligned ITS_LIVE cubes that overlap old cubes of a
given RGI region by granule_count.

Usage:
   python cubes_by_granule_count_100km_to_61440m.py \
      OLD_CATALOG.json NEW_CATALOG.json --rgi-code NN -o out.csv

Greenland case:
   python cubes_by_granule_count_100km_to_61440m.py \
      ../../aws/regions/catalog_v02_mosaics.json \
      ../datacube_catalog_chunk_aligned_10.12.2026.json \
      --rgi-code 5 -o rgi5_greenland.csv

Overlap is tested in each cube's projected coordinates
('geometry_epsg'), and only between cubes with the same EPSG, so
regions that span several projections (Alaska, Antarctica, High
Mountain Asia, ...) are handled without any reprojection.
"""
import argparse
import csv
import json
from collections import defaultdict


def bbox(feature):
   """(xmin, ymin, xmax, ymax) of properties['geometry_epsg']."""
   ring = feature["properties"]["geometry_epsg"]["coordinates"][0]
   xs = [p[0] for p in ring]
   ys = [p[1] for p in ring]
   return min(xs), min(ys), max(xs), max(ys)


def main():
   ap = argparse.ArgumentParser(
      description=__doc__,
      formatter_class=argparse.RawDescriptionHelpFormatter)
   ap.add_argument(
      "old_catalog",
      help="old catalog with RGI_CODE / FULL_NAME properties")
   ap.add_argument(
      "new_catalog",
      help="new chunk-aligned catalog with granule_count")
   ap.add_argument(
      "--rgi-code", type=int, required=True,
      help="RGI_CODE of the old cubes that define the region")
   ap.add_argument(
      "--name", default=None,
      help="optional: keep only old cubes whose FULL_NAME equals "
            "this (e.g. 'Greenland Periphery' to drop mislabelled "
            "neighbours)")
   ap.add_argument(
      "-o", "--output", default=None,
      help="output CSV "
            "(default: rgi<code>_cubes_by_granule_count.csv)")
   ap.add_argument(
      "--min-overlap", type=float, default=0.0,
      help="drop new cubes whose overlap with the old footprint "
            "is <= this percent of the cube area ")
   ap.add_argument(
      "--num-granules", type=float, default=100000,
      help="minimum number of granules for the result cubes ")
   ap.add_argument(
      "--top", type=int, default=20,
      help="rows to print to the console")
   args = ap.parse_args()
   out_path = (
      args.output or f"rgi{args.rgi_code}_cubes_by_granule_count.csv"
   )

   old = json.load(open(args.old_catalog))["features"]
   new = json.load(open(args.new_catalog))["features"]

   # old cubes of the requested region, grouped by EPSG
   old_by_epsg = defaultdict(list)
   n_old = 0
   for f in old:
      p = f["properties"]
      if p["RGI_CODE"] != args.rgi_code:
         continue
      if args.name and p["FULL_NAME"] != args.name:
         continue
      old_by_epsg[p["epsg"]].append((bbox(f), p["FULL_NAME"]))
      n_old += 1
   if not n_old:
      raise SystemExit(
         f"no old cubes with RGI_CODE {args.rgi_code}"
         + (f" and FULL_NAME '{args.name}'" if args.name else "")
      )
   epsg_summary = ", ".join(
      f"{e} x{len(v)}" for e, v in sorted(old_by_epsg.items())
   )
   print(f"old cubes with RGI_CODE {args.rgi_code}: {n_old} "
         f"(EPSG: {epsg_summary})")

   rows = []
   for f in new:
      p = f["properties"]
      olds = old_by_epsg.get(p["epsg"])
      if not olds:
         continue
      x0, y0, x1, y1 = bbox(f)
      area = (x1 - x0) * (y1 - y0)
      overlap, k, names = 0.0, 0, set()
      for (ox0, oy0, ox1, oy1), name in olds:
         w = min(x1, ox1) - max(x0, ox0)
         h = min(y1, oy1) - max(y0, oy0)
         # positive-area overlap only; edge touching ignored
         if w > 0 and h > 0:
            overlap += w * h
            k += 1
            names.add(name)
      pct = 100 * overlap / area
      if k and pct > args.min_overlap:
         rows.append({
            "cube_id": p["cube_id"], "epsg": p["epsg"],
            "granule_count": p["granule_count"],
            "roi": p["roi_percent_coverage"], "pct": pct, "k": k,
            "names": "; ".join(sorted(names)),
            "bbox": (x0, y0, x1, y1), "url": p["zarr_url"],
         })

   rows.sort(key=lambda r: r["granule_count"])
   print(f"new cubes overlapping them: {len(rows)}")

   with open(out_path, "w", newline="") as fh:
      w = csv.writer(fh)
      w.writerow([
         "rank", "cube_id", "epsg", "granule_count",
         "roi_percent_coverage", "overlap_with_old_pct",
         "n_old_cubes", "old_region_name",
         "x_min", "y_min", "x_max", "y_max", "zarr_url",
      ])
      for i, r in enumerate(rows, 1):
         w.writerow([
            i, r["cube_id"], r["epsg"], r["granule_count"],
            round(r["roi"], 3), round(r["pct"], 1), r["k"],
            r["names"], *r["bbox"], r["url"],
         ])
   print(f"wrote {out_path}")

   print(f"lowest {args.top}:")
   num_displayed = 0
   for r in rows:
      if num_displayed == args.top:
         break

      if r['granule_count'] >= args.num_granules:
         print(f"  {r['granule_count']:>8}  {r['cube_id']}  "
               f"overlap {r['pct']:.0f}% roi {r['roi']:.0f}%  {r['names']}")
         num_displayed += 1


if __name__ == "__main__":
   main()
