#!/usr/bin/env python3
"""List the ITS_LIVE granules that might intersect one or more
datacubes, from directory names only.

Granules are stored in 10-degree tile directories named like N70W070.
For every cube the script takes its lon/lat outline from the catalog,
adds a safety margin, picks the tile directories that fall inside that
window, and lists the .nc files in them.  No granule is opened, so this
is a rough, over-inclusive candidate list: the real overlap test is
left to the cube code.  Output is a JSON list of unique granule URLs
and nothing else.

Tile naming convention (inferred from the ITS_LIVE catalog URLs): the
label is the 10-degree value truncated toward zero, e.g. N70W070 =
lat 70..80, lon -80..-70.

Example:
   python3 find_cube_granules.py \\
      --catalog datacube_catalog_chunk_aligned_10.12.2026.json \\
      --cube-id ITS_LIVE_velocity_EPSG3413_61440m_X122872_Y-675832 \\
      --prefix s3://its-live-data-test/velocity_image_pair \\
      -o granules.json
"""
import argparse
import json
import math
import re
import sys

import fsspec

TILE_RE = re.compile(r"^([NS])(\d{2})([EW])(\d{3})$")


def log(*a):
   print(*a, file=sys.stderr, flush=True)


# ---------------------------------------------------------------- tiles
def tile_cell(name):
   """(lat0, lat1, lon0, lon1) covered by a tile label such as
   N70W070 (truncation convention)."""
   m = TILE_RE.match(name)
   ns, lat = m.group(1), int(m.group(2))
   ew, lon = m.group(3), int(m.group(4))
   lat0, lat1 = (lat, lat + 10) if ns == "N" else (-lat - 10, -lat)
   lon0, lon1 = (lon, lon + 10) if ew == "E" else (-lon - 10, -lon)
   return lat0, lat1, lon0, lon1


def lon_overlap(a0, a1, b0, b1):
   return any(
      a0 < b1 + s and a1 > b0 + s for s in (-360.0, 0.0, 360.0)
   )


def cube_window(lonlat_bounds, margin_deg):
   """Conservative (lat0, lat1, lon0, lon1) around a cube;
   lon None = all longitudes."""
   lon0, lat0, lon1, lat1 = lonlat_bounds
   lat0, lat1 = lat0 - margin_deg, lat1 + margin_deg
   # antimeridian / pole
   if lon1 - lon0 > 180 or max(abs(lat0), abs(lat1)) >= 85:
      return lat0, lat1, None, None
   max_lat = min(max(abs(lat0), abs(lat1)), 89)
   coslat = math.cos(math.radians(max_lat))
   mlon = margin_deg / max(coslat, 0.05)
   return lat0, lat1, lon0 - mlon, lon1 + mlon


def tile_hits_window(tile_name, window):
   la0, la1, lo0, lo1 = tile_cell(tile_name)
   wla0, wla1, wlo0, wlo1 = window
   return (
      la0 < wla1 and la1 > wla0
      and (wlo0 is None or lon_overlap(lo0, lo1, wlo0, wlo1))
   )


def discover_tiles(fs, root, max_depth=4):
   """Tile directories (names like N70W070) anywhere under root,
   e.g. root/<mission>/v02/N70W070."""
   tiles, stack = [], [(root.rstrip("/"), 0)]
   while stack:
      d, depth = stack.pop()
      for e in fs.ls(d, detail=True):
         if e["type"] != "directory":
            continue
         path = e["name"].rstrip("/")
         if TILE_RE.match(path.rsplit("/", 1)[-1]):
            tiles.append(path)
         elif depth < max_depth:
            stack.append((path, depth + 1))
   return tiles


# -------------------------------------------------------------- catalog
def load_cubes(catalog_path, wanted):
   by_id = {}
   for f in json.load(open(catalog_path))["features"]:
      ring = f["geometry"]["coordinates"][0]
      lon, lat = [q[0] for q in ring], [q[1] for q in ring]
      by_id[f["properties"]["cube_id"]] = (
         min(lon), min(lat), max(lon), max(lat)
      )
   cubes = {}
   for w in wanted:
      hits = [w] if w in by_id else [k for k in by_id if k.endswith(w)]
      if len(hits) != 1:
         reason = (
            "not found" if not hits else f"ambiguous: {hits[:5]}"
         )
         raise SystemExit(f"cube id '{w}': {reason}")
      cubes[hits[0]] = by_id[hits[0]]
   return cubes


# ----------------------------------------------------------------- main
def main():
   ap = argparse.ArgumentParser(
      description=__doc__,
      formatter_class=argparse.RawDescriptionHelpFormatter)
   ap.add_argument(
      "--catalog", required=True,
      help="new chunk-aligned catalog GeoJSON "
           "(cube_id and lon/lat geometry)")
   ap.add_argument(
      "--cube-id", action="append", default=[],
      help="cube_id or a unique suffix such as "
           "EPSG3413_61440m_X122872_Y-675832; repeatable")
   ap.add_argument(
      "--prefix",
      default="s3://its-live-data-test/velocity_image_pair",
      help="root of the granules (s3:// or a local path)")
   ap.add_argument("-o", "--output", default="granules.json")
   ap.add_argument(
      "--margin-deg", type=float, default=3.0,
      help="degrees added around each cube when choosing tile "
           "directories (default 3)")
   ap.add_argument(
      "--profile",
      help="AWS profile to use for S3; by default access is "
           "anonymous (public bucket)")
   args = ap.parse_args()

   if not args.cube_id:
      ap.error("give at least one --cube-id")
   cubes = load_cubes(args.catalog, args.cube_id)

   opts = {}
   if args.prefix.startswith("s3://"):
      if args.profile:
         opts["profile"] = args.profile
      else:
         # unsigned requests; AWS credentials in the environment
         # are ignored
         opts["anon"] = True
   fs, root = fsspec.core.url_to_fs(args.prefix, **opts)

   tiles = discover_tiles(fs, root)
   log(f"{len(tiles)} tile directories under {args.prefix}")
   keep = set()
   for cube_id, bounds in cubes.items():
      window = cube_window(bounds, args.margin_deg)
      hit = [
         t for t in tiles
         if tile_hits_window(t.rsplit("/", 1)[-1], window)
      ]
      keep.update(hit)
      names = ", ".join(sorted(t.rsplit("/", 1)[-1] for t in hit))
      log(f"{cube_id}: {names or 'no tiles'}")

   urls = set()
   for i, d in enumerate(sorted(keep), 1):
      found = [
         fs.unstrip_protocol(p)
         for p in fs.ls(d, detail=False) if p.endswith(".nc")
      ]
      urls.update(found)
      log(f"  listed {d}: {len(found)} granules [{i}/{len(keep)}]")

   with open(args.output, "w") as fh:
      json.dump(sorted(urls), fh, indent=1)
   log(f"wrote {len(urls)} granule URLs to {args.output}")


if __name__ == "__main__":
   main()
