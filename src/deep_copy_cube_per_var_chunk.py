"""
Deep-copy a virtual ITS_LIVE datacube to a real Zarr v3 store.

For an s3:// --output-store: uploads each variable's finished zarr chunk to
S3 as soon as it's done (write locally -> consolidate metadata -> copy that
chunk's subtree `{var}/c/{chunk_idx}/` -- covers every spatial shard
regardless of --xy-shard-multiplier -- plus root zarr.json to S3 -> delete
the local copy -> mark done if --progress-dir is set), instead of writing
the whole store locally and uploading once at the end. Keeps the S3 store
valid/browsable throughout the run, so a crash only loses the in-flight
chunk. Supersedes deep_copy_cube_per_var.py's single-upload-at-the-end
approach as the production creation script. The S3 copy granularity (whole
chunk) is coarser than the internal write granularity (see
INT_CHUNK_SPLITS/FLOAT_CHUNK_SPLITS) since a zarr chunk is atomic anyway.
The store's skeleton (root + every array's zarr.json + coordinate/static
data) is uploaded once up front, before any chunk lands, so S3 always has
valid metadata to resolve against -- genuinely once, not once-per-attempt:
with --progress-dir, its own marker (skeleton_is_done()) stops a resume
from re-deriving and re-uploading it (and, with it, `time`'s CF encoding)
on top of what every already-uploaded chunk has depended on staying put.

For a local --output-store: writes straight into it instead -- no
--local-staging-dir, no per-chunk upload/consolidate, no --progress-dir
(resumability is S3-specific) -- there's no separate publish target to
protect; only the per-(variable, chunk) write loop itself is reused.

Resumable when --progress-dir is given (s3:// output only) -- per-
(variable,chunk) and skeleton markers let a retry skip whatever a prior
attempt finished, and the chunking parameters are recorded/re-checked so a
mismatched resume fails loudly instead of silently corrupting the store.
See deep_copy_cube_progress._Progress. Without --progress-dir this behaves
exactly as before, including refusing to overwrite an existing
--output-store.

Update path: when --progress-dir is given and already marks --output-store
complete, the same command line instead appends any layers the virtual
cube has gained since creation -- no separate update script or extra CLI
flags. New layers are matched by position: index >= the store's current
'time' length is new, assuming the virtual cube is append-only (matches
virtual_itslive_cube_per_chunk_update.py's own model). There's no separate
backup step: each whole zarr time-chunk is still uploaded one at a time, so
a failed write just leaves its `.done` marker unset -- a retry redoes only
that chunk, and the old S3 chunk is never overwritten until its replacement
fully lands. Every time-indexed array is resized to the new layer count up
front, in one pass, before any chunk is (re)written, mirroring creation's
own atomicity; if the old length wasn't an exact multiple of the chunk
size, the boundary chunk's real bytes are merged in from S3 first, so
resizing doesn't expose zarr's fill-value padding as legitimate old data
(see _prepare_array_for_update()). The store's declared shape is NOT a
reliable "done" signal once an update starts: _upload_chunk() re-uploads
the root zarr.json (every array's shape) after the first chunk of ANY
variable lands, so the store looks fully updated the moment one variable
starts -- _find_incomplete_update() detects an interrupted attempt and
resumes from its recorded old_total_layers instead of trusting that shape.
Every array open on this path passes use_consolidated=False for the same
reason: a stale consolidated root block (left over from creation, or from
an update's own first chunk) would otherwise report a pre-resize shape and
make a later append a silent no-op.

Usage examples:
python src/deep_copy_cube_per_var_chunk.py \
   --input-store my_virtual_cube.icechunk \
   --output-store s3://its-live-data/path/to/my_deep_copy_cube.zarr \
   --local-staging-dir /local/scratch/my_deep_copy_cube.zarr \
   --progress-dir s3://its-live-data/path/to/deep_copy_progress

# Local output (e.g. for dev/testing) -- writes directly, no staging:
python src/deep_copy_cube_per_var_chunk.py \
   --input-store my_virtual_cube.icechunk \
   --output-store my_deep_copy_cube.zarr
"""
import gc
import glob
import json
import logging
import os
import shutil
import sys
import time
import warnings
from datetime import datetime

import dask.array as da
import numpy as np
import s3fs
import xarray as xr
import zarr
from xarray.coding.times import encode_cf_datetime
from zarr.errors import UnstableSpecificationWarning, ZarrUserWarning

import itslive_utils
import sensors
import utils
from itscube_types import CubeFormat, ImgPairInfo, Vars
from sensorFilters import SensorExcludeFilter
from deep_copy_cube import (
   ROOT_METADATA_FILE,
   TIME_CHUNK_VALUE,
   X_Y_CHUNK_VALUE,
   TIME_CHUNK_VALUE_1D,
   XY_SHARD_MULTIPLIER,
   open_virtual_cube,
   split_vars_by_time,
   build_encoding,
   _reset_write_encoding,
   resolve_output_store,
   split_time_vars_by_rank,
   validate_local_staging_dir
)
from deep_copy_cube_progress import (
   SUCCESS_MARKER,
   _Progress,
   _log_resume_or_fresh,
   _s3_copy,
)

# Set up logging
logging.basicConfig(
   level=logging.INFO,
   format='%(asctime)s - %(levelname)s - %(message)s',
   datefmt='%Y-%m-%d %H:%M:%S'
)


# Suppress Zarr V3 unstable string dtype warnings, same rationale as
# deep_copy_cube.py.
warnings.filterwarnings('ignore', category=UnstableSpecificationWarning)

# Consolidated metadata isn't part of the Zarr V3 spec yet, but every store
# here is written zarr_format=3, consolidated=True deliberately (fast
# single-request opens); the warning fires on every consolidate/open (this
# module's _upload_chunk() alone calls consolidate_metadata() once per
# chunk) and adds nothing actionable.
warnings.filterwarnings('ignore', category=ZarrUserWarning, message='Consolidated metadata')


# Sub-writes per whole zarr time-chunk for a 3D variable, by dtype. MEASURED
# (2026-09-16, see src/wiki/07_Deep_Copy_Time_Chunking_And_Write_
# Amplification.md), not theoretical: a whole-chunk int write measured 2.4x
# SLOWER than two half-chunk writes at production scale (RAM/swap was
# clean; root cause not isolated). FLOAT_CHUNK_SPLITS can't drop to 1
# regardless -- a float32 whole chunk at 512x512/time_chunk=20000 is ~39 GiB
# on a 32 GB box. Re-benchmark before changing either value.
INT_CHUNK_SPLITS = 2
FLOAT_CHUNK_SPLITS = 2

# Radar-only (Sentinel-1, NISAR) variables -- optical granules carry
# all-missing placeholders instead (virtual_itslive_cube.py). Equally
# eligible for the whole-chunk skip below on any all-optical time range.
RADAR_ONLY_VARS = {Vars.m11, Vars.m12, Vars.vr, Vars.va}

# Mission groups whose granules are radar (SAR).
RADAR_GROUP_IDS = {sensors.SENTINEL1.id, sensors.NISAR.id}


# Time-chunk of _filtered_view()'s never-computed 3D placeholders; only bounds
# the template write's task count.
PLACEHOLDER_TIME_CHUNK = 20000


def _cleanup_local_zarr_stores():
   """Remove every top-level *.zarr entry in the current working directory.

   Guards against a reused EC2 instance (e.g. after a spot termination or
   crash mid-run): resolve_output_store() only clears the exact path this
   run is about to write to, so a store left behind by a *different* prior
   job (different name) would otherwise just sit there consuming disk
   across runs.
   """
   for path in glob.glob('*.zarr'):
      logging.info(f'Removing pre-existing local zarr store {path}')
      if os.path.isdir(path):
         shutil.rmtree(path)
      else:
         os.remove(path)


@itslive_utils.retry_decorator(max_retries=5)
def _load_batch(cube, var_name, start, stop, num_load_workers=None, kept_idx=None):
   """Materialize `var_name`'s [start:stop) time slice from `cube`, retrying
   on any exception -- icechunk's s3_store() (unlike obstore.S3Store used
   elsewhere in this pipeline) has no retry/backoff of its own.

   Args:
      cube (xr.Dataset): the virtual datacube.
      var_name (str): variable to load.
      start (int): first layer index to load.
      stop (int): one past the last layer index to load.
      num_load_workers (int): dask threaded-scheduler size for this
         .load() call; each granule is one dask task. None leaves
         dask's own default (CPU core count).
      kept_idx (np.ndarray): when `cube` is the unfiltered source cube,
         the source-layer index of every output layer (see
         _kept_layer_indices()); [start:stop) then counts output layers.
         Selected as a basic slice over just this batch's source range
         plus a small in-range pick, so the dask graph never sees a
         cube-wide fancy index. None means `cube` is already in output
         order.
   """
   load_kwargs = {'scheduler': 'threads'}
   if num_load_workers is not None:
      load_kwargs['num_workers'] = num_load_workers

   if kept_idx is None:
      selected = cube[[var_name]].isel({utils.Coords.TIME: slice(start, stop)})
   else:
      # Get all cube layer indices to be kept
      source_idx = kept_idx[start:stop]
      first = int(source_idx[0])

      # Span of all original cube layer indices, including excluded ones
      span = int(source_idx[-1]) + 1 - first
      selected = cube[[var_name]].isel({utils.Coords.TIME: slice(first, first + span)})
      # If any of the indices are skipped in the span, then compute indices
      # relative to the  positions relative to the slice
      if source_idx.size != span:
         selected = selected.isel({utils.Coords.TIME: source_idx - first})

   return selected.drop_vars(
      [utils.Coords.TIME, utils.Coords.Y, utils.Coords.X], errors='ignore'
   ).load(**load_kwargs)


def _compute_radar_mask(cube, total_layers):
   """Classify each of `cube`'s first `total_layers` layers as radar or not.

   Classifies via SensorExcludeFilter.map_sensor_to_group() on
   (mission_img1, satellite_img1), assuming every radar-classified granule
   genuinely carries M11/M12/vr/va (true for Sentinel-1; NISAR included in
   RADAR_GROUP_IDS ahead of its planned addition). An unrecognized sensor
   raises KeyError on purpose -- guessing "optical" would silently skip
   real data.

   Args:
      cube (xr.Dataset): the virtual datacube.
      total_layers (int): number of leading layers to classify.

   Returns:
      np.ndarray of bool: True for each layer whose granule is a radar
         (SAR) mission -- the layers for which RADAR_ONLY_VARS carries
         real data rather than an all-missing placeholder.
   """
   sensor_info = cube[[ImgPairInfo.mission_img1, ImgPairInfo.satellite_img1]].isel(
      {utils.Coords.TIME: slice(0, total_layers)}
   ).load()

   group_ids = SensorExcludeFilter.map_sensor_to_group(
      sensor_info[ImgPairInfo.satellite_img1].values,
      sensor_info[ImgPairInfo.mission_img1].values
   )
   return np.isin(group_ids, list(RADAR_GROUP_IDS))


def _parse_sensor_groups(labels):
   """Map sensor-group labels (e.g. 'S1') to their sensors.SensorGroup ids,
   failing on an unknown label before any S3 work starts -- a typo would
   otherwise silently exclude nothing.

   Args:
      labels (list of str): sensors.SensorGroup.label values.

   Returns:
      list of int: matching sensors.SensorGroup.id values, in input order.
   """
   label_to_id = {group.label: group_id for group_id, group in sensors.ALL_GROUPS.items()}
   unknown = [label for label in labels if label not in label_to_id]
   if unknown:
      raise ValueError(
         f'Unknown sensor group label(s) {unknown}; expected any of '
         f'{sorted(label_to_id)}'
      )

   return [label_to_id[label] for label in labels]


def _kept_layer_indices(cube, group_ids):
   """Source-layer indices of every layer NOT belonging to `group_ids`.

   Classifies the same way as _compute_radar_mask() (an unrecognized sensor
   raises KeyError). Returns indices rather than a filtered cube: a boolean
   isel() over the dask-backed cube (one chunk per granule) inflates every
   variable's task graph -- measured 289 s and 400k -> 680k tasks per
   variable at 400k layers, which OOMs the template write. See
   _filtered_view() and _load_batch(kept_idx=).

   Args:
      cube (xr.Dataset): the virtual datacube.
      group_ids (list of int): sensors.SensorGroup ids to exclude; empty
         returns None.

   Returns:
      np.ndarray of int, or None: ascending (original mid_date order)
         source indices of the kept layers; None when nothing is excluded.
   """
   if not group_ids:
      return None

   sensor_info = cube[[ImgPairInfo.mission_img1, ImgPairInfo.satellite_img1]].load()
   layer_group_ids = SensorExcludeFilter.map_sensor_to_group(
      sensor_info[ImgPairInfo.satellite_img1].values,
      sensor_info[ImgPairInfo.mission_img1].values
   )
   is_excluded = np.isin(layer_group_ids, group_ids)

   excluded_labels = [sensors.ALL_GROUPS[group_id].label for group_id in group_ids]
   logging.info(
      f'Excluding {np.count_nonzero(is_excluded)} of {is_excluded.size} layers '
      f'belonging to sensor group(s) {excluded_labels}; keeping '
      f'{np.count_nonzero(~is_excluded)}'
   )

   return np.flatnonzero(~is_excluded)


def _filtered_view(cube, kept_idx):
   """Cheap output-order stand-in for `cube` restricted to `kept_idx`: 1D
   time variables and 'time' are indexed directly (each is a single dask
   chunk), and every 3D variable is an uncomputed placeholder of the
   filtered shape with the original dtype/attrs/encoding. Good for
   everything that needs metadata, 1D values or 'time' -- the template,
   build_encoding(), radar mask, 1D writes. Never read 3D pixels from it;
   use the unfiltered cube with _load_batch(kept_idx=) for those.

   Args:
      cube (xr.Dataset): the unfiltered virtual datacube.
      kept_idx (np.ndarray): from _kept_layer_indices(); None returns
         `cube` itself.

   Returns:
      xr.Dataset: view with len(kept_idx) layers.
   """
   if kept_idx is None:
      return cube

   vars_3d = [
      v for v in cube.data_vars
      if utils.Coords.TIME in cube[v].dims and cube[v].ndim == 3
   ]
   view = cube.drop_vars(vars_3d).isel({utils.Coords.TIME: kept_idx})

   num_kept = kept_idx.size
   for var_name in vars_3d:
      variable = cube[var_name].variable
      placeholder = da.empty(
         (num_kept,) + variable.shape[1:], dtype=variable.dtype,
         chunks=(min(max(num_kept, 1), PLACEHOLDER_TIME_CHUNK),) + variable.shape[1:]
      )
      view[var_name] = xr.Variable(
         variable.dims, placeholder, attrs=variable.attrs, encoding=variable.encoding
      )

   return view[list(cube.data_vars)]


def _fill_nan_in_place(values, fill_value):
   """Replace NaN in `values` with `fill_value` in place -- byte-identical to
   xarray's CF encoder (CFMaskCoder.encode), but without its allocations. A
   region write always re-derives encoding from the store
   (_reset_write_encoding() has no effect there), so xarray's `fillna`
   allocates a full bool mask + inverse + output copy on every write, for
   every variable with a CF fill -- including ints, where it's a no-op. For
   a 10000-layer float32 batch at 512x512 that's ~14.7 GiB of temporaries on
   top of a 9.8 GiB batch: the real cause of a production M11/M12 OOM (and,
   via a forced-down batch size, a ~2x runtime regression). np.copyto with
   `where=` allocates only the mask.

   No-ops: int/uint batches (mask_and_scale=False) can't contain NaN;
   fill_value=None means no CF fill (see deep_copy_cube.NO_FILL_VARS); a NaN
   fill_value already matches.

   Args:
      values (np.ndarray): array to patch in place.
      fill_value (float): CF fill to substitute for NaN; None for a
         variable with no CF fill.
   """
   if fill_value is None or values.dtype.kind != 'f':
      return

   if np.isnan(fill_value):
      return

   np.copyto(values, fill_value, where=np.isnan(values))


def _log_duplicate_time_granules(cube, written_time, duplicate_time_granules_file=None):
   """Log the granule URL and decoded datetime for every position sharing a
   duplicated raw 'time' value, so a duplicate-time RuntimeError can be
   diagnosed without re-deriving positions by hand.

   Indexes `cube` (not `written_time`) for the URL/decoded datetime:
   position order is identical between the two (both cover the same
   leading total_layers slice) and `cube`'s own 'time' is CF-decoded,
   unlike `written_time`, which the caller reads raw on purpose.

   Args:
      cube (xr.Dataset): the virtual datacube `written_time`'s positions
         index into.
      written_time (np.ndarray): raw (CF-undecoded) 'time' values read
         back from the local store.
      duplicate_time_granules_file (str): if given, also write every
         duplicated raw time value and its colliding granule URLs to this
         path as JSON ({str(raw time value): [granule url, ...]}). None
         skips the write.
   """
   values, counts = np.unique(written_time, return_counts=True)
   dup_values = values[counts > 1]

   duplicates = {}
   for dup_value in dup_values:
      positions = np.nonzero(written_time == dup_value)[0]
      decoded_times = cube[utils.Coords.TIME].values[positions]
      urls = cube[Vars.url].values[positions]

      details = '; '.join(
         f'position {pos}: {url!r} (decoded time {decoded_time})'
         for pos, decoded_time, url in zip(positions, decoded_times, urls)
      )
      logging.error(f'Duplicate raw time value {dup_value!r} -- {details}')

      if duplicate_time_granules_file is not None:
         duplicates[str(dup_value)] = [str(url) for url in urls]

   if duplicate_time_granules_file is not None:
      with open(duplicate_time_granules_file, 'w') as fh:
         json.dump(duplicates, fh, indent=2)
      logging.info(
         f'Wrote {len(duplicates)} duplicate time value(s) to '
         f'{duplicate_time_granules_file}'
      )


def _upload_chunk(local_store, output_store, var_name, chunk_index):
   """Consolidate `local_store`'s local metadata, sync one finished zarr
   chunk (data + refreshed root zarr.json) from `local_store` to
   `output_store`, then delete the local copy.

   `{var_name}/c/{chunk_index}` covers every spatial shard under that
   time-chunk regardless of --xy-shard-multiplier ('time' is always first
   under 'c/'); for a 1D variable the same path is a plain file instead, so
   copy/delete both branch on os.path.isdir() (`aws s3 cp --recursive`
   errors on a file source). Delete is safe: chunk_index is never revisited
   by any caller, and _s3_copy() raises (rather than returning) on total
   failure, so a failed upload always leaves its local chunk in place to
   retry from.

   Args:
      local_store (str): local staging store path.
      output_store (str): s3:// destination to sync the chunk to.
      var_name (str): variable the chunk belongs to.
      chunk_index (int): index of the zarr chunk along time.
   """
   chunk_dir = f'{var_name}/c/{chunk_index}'
   local_chunk_path = os.path.join(local_store, chunk_dir)

   if not os.path.exists(local_chunk_path):
      # zarr's write_empty_chunks=False (the zarr-python default) silently
      # skips writing a chunk whose values all equal the array's fill_value
      # -- e.g. an all-optical time range for a radar-only derived variable
      # like M11_dr_to_vr_factor/M12_dr_to_vr_factor (1D, so not covered by
      # RADAR_ONLY_VARS's whole-chunk skip, which only guards the 3D write
      # path). Nothing was written locally, so there's nothing to sync --
      # it already reads back as fill_value via the template's metadata.
      logging.info(
         f'{chunk_dir}: not written locally (all-fill chunk skipped by '
         'zarr write_empty_chunks) -- nothing to upload'
      )
      return

   zarr.consolidate_metadata(local_store)

   chunk_is_dir = os.path.isdir(local_chunk_path)
   _s3_copy(
      local_chunk_path,
      f'{output_store.rstrip("/")}/{chunk_dir}',
      recursive=chunk_is_dir
   )
   _s3_copy(
      os.path.join(local_store, ROOT_METADATA_FILE),
      f'{output_store.rstrip("/")}/{ROOT_METADATA_FILE}',
      recursive=False
   )

   if chunk_is_dir:
      shutil.rmtree(local_chunk_path)
   else:
      os.remove(local_chunk_path)


def _write_var_3d_and_upload(
   cube, local_store, output_store, var_name, chunk_size, total_layers,
   fill_value=None, is_radar=None, num_load_workers=None, progress=None,
   start_layer=0, kept_idx=None
):
   """Write one 3D (time,y,x) variable in half-chunk pieces via the raw
   zarr array API (not to_zarr()/the CF encoder), uploading each whole
   zarr chunk from `local_store` to `output_store` as soon as it's locally
   complete. Neither optimization changes a byte on disk -- see
   INT_CHUNK_SPLITS and _fill_nan_in_place(): half-chunk writes (measured
   faster than whole-chunk even for ints, despite write-amplification
   theory saying otherwise) and raw writes (skips the CF encoder's
   ~1.5x-batch allocation; safe since the template already fixed
   shape/dtype/chunks/fill_value -- only pixels are left to place).

   Raises ValueError if dims aren't (time,y,x) -- refuses to transpose
   rather than silently allocate a full extra batch copy.

   Args:
      cube (xr.Dataset): the virtual datacube `var_name` is read from.
      local_store (str): local staging store path.
      output_store (str): destination each finished chunk is uploaded to;
         if equal to `local_store` (a local `output_store`), no upload
         happens since `local_store` already IS the final destination.
      var_name (str): the 3D variable to write.
      chunk_size (int): zarr chunk size along time.
      total_layers (int): number of leading layers to write.
      fill_value (float): CF fill substituted for NaN before the raw
         write (see _fill_nan_in_place()); None for a variable with no
         CF fill.
      is_radar (np.ndarray): per-layer radar/optical mask; for a
         RADAR_ONLY_VARS variable, a whole chunk with no True layers is
         skipped entirely (never written by the template either, so it
         reads back as fill_value). None disables the skip.
      num_load_workers (int): forwarded to each batch's _load_batch()
         call.
      progress (_Progress): enables resumability -- this variable's own
         marker is checked first, then each chunk's, before doing that
         chunk's work.
      start_layer (int): used by _update_existing_cube() -- the
         outer chunk loop starts at start_layer's own chunk instead of
         chunk 0, and only that one boundary chunk's write/radar-check
         is narrowed to [start_layer, chunk_stop); every other chunk is
         unaffected. 0 (the default) reproduces the original code path
         exactly.
      kept_idx (np.ndarray): with sensor exclusion, `cube` is the
         unfiltered source cube and this maps output position -> source
         layer (see _load_batch()); chunk/shard/marker logic stays in
         output positions. None when `cube` is already in output order.
   """
   expected_dims = (utils.Coords.TIME, utils.Coords.Y, utils.Coords.X)
   if cube[var_name].dims != expected_dims:
      raise ValueError(
         f'{var_name} has dims {cube[var_name].dims}, expected '
         f'{expected_dims}; refusing to transpose (would allocate a full '
         f'extra copy of every batch)'
      )

   if progress is not None and progress.var_is_done(var_name):
      logging.info(
         f'{var_name}: already fully processed in a previous attempt, skipping'
      )
      return

   splits = FLOAT_CHUNK_SPLITS if cube[var_name].dtype.kind == 'f' else INT_CHUNK_SPLITS
   write_span = max(1, chunk_size // splits)
   check_radar = is_radar is not None and var_name in RADAR_ONLY_VARS
   num_chunks = 0
   num_skipped = 0
   num_resumed = 0

   # use_consolidated=False is load-bearing, not defensive: the update
   # caller (_update_existing_cube()) resize()s this array after
   # downloading a skeleton whose root zarr.json still carries creation's
   # consolidated block, which zarr prefers over the array's own (correctly
   # resized) one -- a consolidated open would report the PRE-resize shape,
   # making every append past it a SILENT no-op (no exception, chunk marked
   # done, layers read back as fill value). Reproduced by
   # utils/check_stale_consolidated_metadata.py.
   #
   # Safe to open once: consolidate_metadata() below only rewrites root
   # zarr.json, never this array's own metadata.
   target = zarr.open_group(
      local_store, mode='r+', zarr_format=3, use_consolidated=False
   )[var_name]

   first_chunk_start = (start_layer // chunk_size) * chunk_size
   for chunk_start in range(first_chunk_start, total_layers, chunk_size):
      chunk_stop = min(chunk_start + chunk_size, total_layers)
      chunk_index = chunk_start // chunk_size
      write_start = max(chunk_start, start_layer)
      num_chunks += 1

      if progress is not None and progress.chunk_is_done(var_name, chunk_index):
         logging.info(
            f'Skipping {var_name} chunk {chunk_start}:{chunk_stop} of '
            f'{total_layers} (already done in a previous attempt)'
         )
         num_resumed += 1
         continue

      if check_radar and not is_radar[write_start:chunk_stop].any():
         logging.info(
            f'Skipping {var_name} chunk {chunk_start}:{chunk_stop} of '
            f'{total_layers} (all-optical, no radar layers present)'
         )
         num_skipped += 1
         if progress is not None:
            progress.mark_chunk_done(var_name, chunk_index)
         continue

      for start in range(write_start, chunk_stop, write_span):
         stop = min(start + write_span, chunk_stop)
         logging.info(f'Materializing {var_name} layers {start}:{stop} of {total_layers}')

         batch = _load_batch(cube, var_name, start, stop, num_load_workers, kept_idx)
         values = batch[var_name].values
         _fill_nan_in_place(values, fill_value)
         target[start:stop, :, :] = values

         logging.info(f'Wrote {var_name} layers {start}:{stop} of {total_layers} to {local_store}')

         del values
         del batch
         gc.collect()

      if local_store != output_store:
         _upload_chunk(local_store, output_store, var_name, chunk_index)
         logging.info(
            f'Uploaded {var_name} chunk {chunk_start}:{chunk_stop} of '
            f'{total_layers} to {output_store}'
         )
      if progress is not None:
         progress.mark_chunk_done(var_name, chunk_index)

   if check_radar and num_skipped:
      logging.info(
         f'{var_name}: skipped {num_skipped} of {num_chunks} chunk(s) '
         f'(all-optical, no radar layers present)'
      )

   if num_resumed:
      logging.info(
         f'{var_name}: resumed past {num_resumed} of {num_chunks} chunk(s) '
         '(already done in a previous attempt)'
      )

   if progress is not None:
      progress.mark_var_done(var_name)


def _write_var_1d_and_upload(
   cube, local_store, output_store, var_name, chunk_size, total_layers,
   num_load_workers=None, progress=None, start_layer=0
):
   """Write one 1D (time,) variable via xarray's to_zarr(region=...), one
   whole zarr chunk per write, uploading each from `local_store` to
   `output_store` as soon as it's done.

   Kept on the xarray/CF-encoding path deliberately, unlike
   _write_var_3d_and_upload(): 1D variables are ~262k times smaller per
   layer, so the encoder's cost is irrelevant while its correctness
   (datetime/string encoding) isn't. Written whole-chunk, not half: every
   1D variable's dask chunking is a single chunk spanning all layers, so
   there's no per-granule task-graph to blow up and RAM is a non-issue
   regardless.

   Args:
      cube (xr.Dataset): the virtual datacube `var_name` is read from.
      local_store (str): local staging store path.
      output_store (str): destination each finished chunk is uploaded to;
         if equal to `local_store` (a local `output_store`), no upload
         happens since `local_store` already IS the final destination.
      var_name (str): the 1D variable to write.
      chunk_size (int): zarr chunk size along time.
      total_layers (int): number of leading layers to write.
      num_load_workers (int): same semantics as
         _write_var_3d_and_upload()'s.
      progress (_Progress): same semantics as
         _write_var_3d_and_upload()'s.
      start_layer (int): same semantics as _write_var_3d_and_upload()'s.
   """
   if progress is not None and progress.var_is_done(var_name):
      logging.info(
         f'{var_name}: already fully processed in a previous attempt, skipping'
      )
      return

   num_chunks = 0
   num_resumed = 0

   first_chunk_start = (start_layer // chunk_size) * chunk_size
   for chunk_start in range(first_chunk_start, total_layers, chunk_size):
      chunk_stop = min(chunk_start + chunk_size, total_layers)
      chunk_index = chunk_start // chunk_size
      write_start = max(chunk_start, start_layer)
      num_chunks += 1

      if progress is not None and progress.chunk_is_done(var_name, chunk_index):
         logging.info(
            f'Skipping {var_name} chunk {chunk_start}:{chunk_stop} of '
            f'{total_layers} (already done in a previous attempt)'
         )
         num_resumed += 1
         continue

      logging.info(f'Materializing {var_name} layers {write_start}:{chunk_stop} of {total_layers}')

      batch = _load_batch(cube, var_name, write_start, chunk_stop, num_load_workers)
      _reset_write_encoding(batch)
      batch.to_zarr(
         local_store,
         mode='r+',
         region={utils.Coords.TIME: slice(write_start, chunk_stop)},
         zarr_format=3,
         consolidated=False
      )

      logging.info(f'Wrote {var_name} layers {write_start}:{chunk_stop} of {total_layers} to {local_store}')

      del batch
      gc.collect()

      if local_store != output_store:
         _upload_chunk(local_store, output_store, var_name, chunk_index)
         logging.info(
            f'Uploaded {var_name} chunk {chunk_start}:{chunk_stop} of '
            f'{total_layers} to {output_store}'
         )
      if progress is not None:
         progress.mark_chunk_done(var_name, chunk_index)

   if num_resumed:
      logging.info(
         f'{var_name}: resumed past {num_resumed} of {num_chunks} chunk(s) '
         '(already done in a previous attempt)'
      )

   if progress is not None:
      progress.mark_var_done(var_name)


def verify_output_store_exists(output_store):
   """Fail fast if the deep-copy store to update doesn't exist yet.

   Args:
      output_store (str): existing deep-copy zarr store to update (s3://
         or local).
   """
   if output_store.startswith(utils.S3_PREFIX):
      s3_path = output_store.replace(utils.S3_PREFIX, '', 1)
      s3 = s3fs.S3FileSystem()

      if not s3.exists(s3_path):
         raise RuntimeError(
            f"Output store {output_store} does not exist in S3; nothing to "
            "update. Run this script without --progress-dir pointed at an "
            "already-complete run to create it first."
         )

   elif not os.path.exists(output_store):
      raise RuntimeError(
         f"Output store {output_store} does not exist locally; nothing to "
         "update."
      )


def get_current_num_layers(output_store):
   """Read the deep-copy store's current length along 'time'.

   Args:
      output_store (str): existing deep-copy zarr store (s3:// or local).

   Returns:
      int: current size of the 'time' dimension.
   """
   with xr.open_zarr(output_store, consolidated=True) as ds:
      return ds.sizes[utils.Coords.TIME]


def _download_store_skeleton(output_store, local_store):
   """Download output_store's metadata skeleton (every zarr.json, no
   chunk/shard payloads) into local_store, so later steps have something to
   open in 'r+' mode before any pixel data is staged.

   Args:
      output_store (str): existing s3:// deep-copy store to update.
      local_store (str): local directory to download the skeleton into.
   """
   command_line = [
      "aws", "s3", "cp", "--recursive",
      output_store, local_store,
      "--exclude", "*/c/*",
   ]
   itslive_utils.s3_copy_using_subprocess(command_line, os.environ.copy())


def _upload_var_metadata(local_store, output_store, var_name):
   """Re-upload one variable's (or 'time's) own zarr.json -- unlike
   creation, this update's resize() changes it (the 'shape' field), and
   _upload_chunk() only ever re-uploads the *root* zarr.json.

   Args:
      local_store (str): staging store path.
      output_store (str): final store path.
      var_name (str): variable (or 'time') whose array was just resized.
   """
   var_meta_path = os.path.join(local_store, var_name, ROOT_METADATA_FILE)
   _s3_copy_file(
      var_meta_path,
      f'{output_store.rstrip("/")}/{var_name}/{ROOT_METADATA_FILE}'
   )


def _s3_copy_file(local_path, s3_path):
   """Upload a single file to S3 (retried, ACL-setting AWS CLI), matching
   deep_copy_cube_progress._s3_copy()'s mechanism -- reimplemented here so
   this module doesn't depend on its internal helper name.

   Args:
      local_path (str): source file.
      s3_path (str): destination s3:// URL.
   """
   command_line = [
      "aws", "s3", "cp", local_path, s3_path,
      "--acl", "bucket-owner-full-control"
   ]
   itslive_utils.s3_copy_using_subprocess(command_line, os.environ.copy())


def _download_boundary_chunk_if_present(s3, output_store, local_store, var_name, chunk_index, is_dir):
   """Download one variable's boundary time-chunk from S3 into local
   staging, if present -- mirrors _upload_chunk()'s path scheme in reverse.
   Absence is legitimate (e.g. a RADAR_ONLY_VARS chunk the creation run
   radar-skipped), not an error: the old portion already reads as
   fill-value and will continue to once resized.

   Args:
      s3 (s3fs.S3FileSystem): used only to check existence.
      output_store (str): final store path.
      local_store (str): staging store path.
      var_name (str): variable name, or 'time'.
      chunk_index (int): this boundary chunk's index along 'time'.
      is_dir (bool): True for a 3D variable's chunk (a directory of spatial
         shards), False for a 1D/'time' chunk (a single file).
   """
   chunk_dir = f'{var_name}/c/{chunk_index}'
   s3_chunk_path = f'{output_store.rstrip("/")}/{chunk_dir}'

   if not s3.exists(s3_chunk_path):
      logging.info(f'{s3_chunk_path} does not exist (never written); nothing to merge')
      return

   local_chunk_path = os.path.join(local_store, chunk_dir)
   command_line = ["aws", "s3", "cp"]
   if is_dir:
      command_line.append("--recursive")
   command_line += [s3_chunk_path, local_chunk_path]
   itslive_utils.s3_copy_using_subprocess(command_line, os.environ.copy())
   logging.info(f'Merged existing boundary chunk {s3_chunk_path} into {local_chunk_path}')


def _prepare_array_for_update(
   s3, output_store, local_store, var_name, chunk_size, old_total_layers,
   new_total_layers, extra_dims_sizes, is_dir
):
   """Resize one time-indexed array to new_total_layers, re-upload its
   metadata, and -- if old_total_layers wasn't an exact multiple of
   chunk_size -- merge in the existing boundary chunk's real data first
   (see module docstring).

   Args:
      s3 (s3fs.S3FileSystem): used only to check existence.
      output_store (str): final store path.
      local_store (str): staging store path.
      var_name (str): variable name, or 'time'.
      chunk_size (int): this array's 'time' chunk size (time_chunk for a 3D
         variable, time_chunk_1d for a 1D one or 'time').
      old_total_layers (int): store's layer count before this update.
      new_total_layers (int): store's layer count after this update.
      extra_dims_sizes (tuple[int]): array's dims after 'time' -- () for
         1D/'time', (y_size, x_size) for a 3D variable.
      is_dir (bool): see _download_boundary_chunk_if_present().
   """
   # use_consolidated=False: the downloaded skeleton carries creation's
   # stale consolidated block, which zarr prefers over each array's own
   # zarr.json -- resizing through it would compute the new shape from the
   # pre-resize one. Harmless here (only ever grows to an absolute target),
   # but the same staleness silently swallows later appends (see
   # _write_time_coord_and_upload() and _write_var_3d_and_upload() above);
   # never read shape through it anywhere on this path.
   group = zarr.open_group(
      local_store, mode='r+', zarr_format=3, use_consolidated=False
   )
   array = group[var_name]
   array.resize((new_total_layers,) + extra_dims_sizes)
   _upload_var_metadata(local_store, output_store, var_name)
   logging.info(f'Resized {var_name} to {new_total_layers} layers and re-uploaded its metadata')

   if old_total_layers % chunk_size != 0:
      boundary_chunk_index = old_total_layers // chunk_size
      _download_boundary_chunk_if_present(
         s3, output_store, local_store, var_name, boundary_chunk_index, is_dir
      )


def _write_time_coord_and_upload(
   cube, local_store, output_store, chunk_size, total_layers,
   start_layer=0, progress=None
):
   """Write newly appended 'time' values into local staging, uploading each
   chunk to S3 as soon as it's done -- same resumable shape as
   _write_var_1d_and_upload(), but for 'time' itself.

   Can't reuse _write_var_1d_and_upload(): its _load_batch() drops 'time'
   from the selection, and a region write of a coordinate-only Dataset is a
   silent no-op in xarray's zarr backend (verified). Writes CF-encoded
   values directly via the zarr array API instead, matching to_zarr()'s own
   encoder -- 'time' is always eagerly loaded already, so there's no S3
   batch to fetch.

   Args:
      cube (xr.Dataset): the virtual datacube.
      local_store (str): staging store path.
      output_store (str): final store path.
      chunk_size (int): 'time' chunk size (time_chunk_1d).
      total_layers (int): store's new total length.
      start_layer (int): first layer to actually (re)write -- same
         semantics as _write_var_3d_and_upload()'s parameter of the same
         name; 0 writes every chunk from scratch.
      progress (_Progress, optional): enables resumability.
   """
   var_name = utils.Coords.TIME
   if progress is not None and progress.var_is_done(var_name):
      logging.info(f'{var_name}: already fully processed in a previous attempt, skipping')
      return

   time_values = cube[var_name].values
   # use_consolidated=False: see _prepare_array_for_update() -- a
   # consolidated open here reports 'time's pre-resize length, making the
   # append below a silent no-op.
   target = zarr.open_group(
      local_store, mode='r+', zarr_format=3, use_consolidated=False
   )[var_name]
   units = target.attrs[utils.Units.name]
   calendar = target.attrs[utils.Units.calendar_name]

   num_chunks = 0
   num_resumed = 0

   first_chunk_start = (start_layer // chunk_size) * chunk_size
   for chunk_start in range(first_chunk_start, total_layers, chunk_size):
      chunk_stop = min(chunk_start + chunk_size, total_layers)
      chunk_index = chunk_start // chunk_size
      write_start = max(chunk_start, start_layer)
      num_chunks += 1

      if progress is not None and progress.chunk_is_done(var_name, chunk_index):
         logging.info(
            f'Skipping {var_name} chunk {chunk_start}:{chunk_stop} of '
            f'{total_layers} (already done in a previous attempt)'
         )
         num_resumed += 1
         continue

      encoded, _, _ = encode_cf_datetime(
         time_values[write_start:chunk_stop], units=units, calendar=calendar
      )
      target[write_start:chunk_stop] = encoded
      logging.info(f'Wrote {var_name} layers {write_start}:{chunk_stop} of {total_layers} to {local_store}')

      _upload_chunk(local_store, output_store, var_name, chunk_index)
      logging.info(
         f'Uploaded {var_name} chunk {chunk_start}:{chunk_stop} of '
         f'{total_layers} to {output_store}'
      )
      if progress is not None:
         progress.mark_chunk_done(var_name, chunk_index)

   if num_resumed:
      logging.info(
         f'{var_name}: resumed past {num_resumed} of {num_chunks} chunk(s) '
         '(already done in a previous attempt)'
      )

   if progress is not None:
      progress.mark_var_done(var_name)


_UPDATE_CONFIG_KEYS = (
   'output_store', 'old_total_layers', 'new_total_layers',
   'time_chunk', 'xy_chunk', 'time_chunk_1d', 'xy_shard_multiplier',
)


def _build_update_config(output_store, old_total_layers, new_total_layers, creation_config):
   """Assemble this update transition's config dict, for validate/write.

   Args:
      output_store (str): existing s3:// deep-copy store to update.
      old_total_layers (int): store's layer count before this update.
      new_total_layers (int): store's layer count after this update.
      creation_config (dict): creation run's own recorded chunking params.
   """
   return {
      'output_store': output_store,
      'old_total_layers': old_total_layers,
      'new_total_layers': new_total_layers,
      'time_chunk': creation_config['time_chunk'],
      'xy_chunk': creation_config['xy_chunk'],
      'time_chunk_1d': creation_config['time_chunk_1d'],
      'xy_shard_multiplier': creation_config['xy_shard_multiplier'],
   }


def _validate_update_config(recorded, current, update_progress):
   """Hard-fail on any mismatch between this attempt's config and a prior
   attempt's recorded one for the same (old_total_layers, new_total_layers)
   transition. Unlike creation's validate_config(), there's no grow/shrink/
   clamp case here: old/new_total_layers are baked into update_progress's
   own base path, so any mismatch at all means the markers underneath no
   longer mean what they claim.

   Args:
      recorded (dict): prior attempt's persisted config.
      current (dict): this attempt's config, from _build_update_config().
      update_progress (_Progress): used only to name the config path in
         the error message.
   """
   mismatched = [
      (key, recorded.get(key), current.get(key))
      for key in _UPDATE_CONFIG_KEYS
      if recorded.get(key) != current.get(key)
   ]
   if mismatched:
      details = '\n'.join(
         f'  {key}: recorded {r!r}, this attempt {c!r}' for key, r, c in mismatched
      )
      raise RuntimeError(
         f"This update attempt's parameters disagree with those a prior "
         f"attempt recorded at {update_progress._config_path()} for the "
         f"same layer range:\n{details}\n"
         f"Delete {update_progress.base} to restart this update range from "
         f"scratch, or investigate why the parameters differ."
      )


def _find_incomplete_update(creation_progress):
   """Scan {creation_progress.base}/updates/ for a transition directory left
   by an interrupted attempt (has run_config.json but no _SUCCESS) -- see
   module docstring for why the store's shape alone can't tell "done" from
   "interrupted".

   Raises RuntimeError if more than one incomplete transition is found --
   at most one update should ever be in flight at a time.

   Args:
      creation_progress (_Progress): rooted at the creation run's own
         progress directory (not namespaced by any transition).

   Returns:
      tuple of (int, int, _Progress, dict) or None: (old_total_layers,
         new_total_layers, update_progress, recorded_update_config) for the
         one incomplete transition found, or None if updates/ is missing or
         empty (the normal case -- a completed transition's directory is
         removed via remove_entirely() unless --keep-progress-markers).
   """
   updates_root = f'{creation_progress.base}/updates'
   if not creation_progress.s3.exists(updates_root):
      return None

   incomplete = []
   for entry in creation_progress.s3.ls(updates_root):
      name = os.path.basename(entry.rstrip('/'))
      parts = name.split('_to_')
      if len(parts) != 2 or not all(part.isdigit() for part in parts):
         continue

      candidate = _Progress(creation_progress.s3, f'{updates_root}/{name}')
      if candidate.is_complete():
         continue

      config = candidate.read_config()
      if config is None:
         # write_config() hadn't landed yet either; nothing to resume from.
         continue

      incomplete.append((int(parts[0]), int(parts[1]), candidate, config))

   if not incomplete:
      return None

   if len(incomplete) > 1:
      found = [f'{old}_to_{new}' for old, new, _, _ in incomplete]
      raise RuntimeError(
         f'Found {len(incomplete)} incomplete update transitions under '
         f'{updates_root}: {found}. At most one update should ever be in '
         f'flight at a time -- investigate manually before rerunning.'
      )

   return incomplete[0]


def _update_existing_cube(
   input_store, output_store, bucket_prefix, progress, local_staging_dir,
   num_load_workers=None, keep_progress_markers=False, exclude_group_ids=()
):
   """Append any layers new to the virtual cube onto an existing, fully
   created deep-copy store, resumably and without a separate backup step
   (see module docstring's update-path paragraph).

   Args:
      input_store (str): virtual cube's icechunk repo (s3:// or local).
      output_store (str): existing deep-copy store to update.
      bucket_prefix (str): S3 prefix the virtual cube's granule references
         resolve against.
      progress (_Progress): the creation run's own progress object -- this
         update's chunking parameters are read from its recorded
         run_config.json, and its own progress markers live in a sub-path
         underneath it.
      local_staging_dir (str): local directory for the skeleton download
         and every write, before syncing back to output_store.
      num_load_workers (int, optional): thread-pool size per batch
         .load() call (None leaves dask's own default).
      keep_progress_markers (bool): keep this update's own progress
         markers instead of removing them on success.
      exclude_group_ids (list of int): sensors.SensorGroup ids dropped from
         the virtual cube before its layers are counted, so the count is
         comparable to a store created with the same exclusion. Must match
         the creation run's exclusion, else the counts disagree.
   """
   verify_output_store_exists(output_store)

   creation_config = progress.read_config()
   if creation_config is None:
      raise RuntimeError(
         f'No run_config.json found at {progress._config_path()} -- the '
         f'creation run for {output_store} must have used --progress-dir '
         f'for this update to know the original chunking parameters '
         f'(time_chunk, xy_chunk, time_chunk_1d, xy_shard_multiplier).'
      )

   time_chunk = creation_config['time_chunk']
   xy_chunk = creation_config['xy_chunk']
   time_chunk_1d = creation_config['time_chunk_1d']
   xy_shard_multiplier = creation_config['xy_shard_multiplier']

   cube = open_virtual_cube(input_store, bucket_prefix)
   new_total_layers = cube.sizes[utils.Coords.TIME]
   logging.info(f'Opened virtual cube {input_store}: {new_total_layers} layers')

   # Unfiltered source cube: 3D pixels are read from it by kept_idx; every
   # other consumer below sees the cheap filtered view (see _filtered_view()).
   source_cube = cube
   kept_idx = _kept_layer_indices(cube, exclude_group_ids)
   if kept_idx is not None:
      cube = _filtered_view(source_cube, kept_idx)
      new_total_layers = kept_idx.size

   incomplete = _find_incomplete_update(progress)
   if incomplete is not None:
      old_total_layers, target_total_layers, update_progress, recorded_update_config = incomplete
      logging.info(
         f'Found an incomplete update at {update_progress.base} '
         f'({old_total_layers} -> {target_total_layers} layers) left by a '
         f'previous interrupted attempt; resuming/repairing it before '
         f'considering any further layers'
      )
      if new_total_layers < target_total_layers:
         raise RuntimeError(
            f'The virtual cube now has only {new_total_layers} layer(s), '
            f'fewer than the {target_total_layers} an interrupted update at '
            f'{update_progress.base} was already targeting -- delete that '
            f'directory and investigate before rerunning.'
         )
      if new_total_layers > target_total_layers:
         logging.warning(
            f'Virtual cube now has {new_total_layers} layers, more than '
            f'the {target_total_layers} this interrupted update was '
            f'targeting; finishing that transition first. Rerun this '
            f'script afterward to pick up the remaining layers.'
         )
      new_total_layers = target_total_layers
      current_update_config = _build_update_config(
         output_store, old_total_layers, new_total_layers, creation_config
      )
      _validate_update_config(recorded_update_config, current_update_config, update_progress)
   else:
      old_total_layers = get_current_num_layers(output_store)
      logging.info(f'{output_store} currently has {old_total_layers} layers')

      if new_total_layers <= old_total_layers:
         logging.info(
            f'{output_store} is already up to date '
            f'({old_total_layers} layers, virtual cube has {new_total_layers})'
         )
         return

      update_progress = _Progress(
         progress.s3, f'{progress.base}/updates/{old_total_layers}_to_{new_total_layers}'
      )
      current_update_config = _build_update_config(
         output_store, old_total_layers, new_total_layers, creation_config
      )
      recorded_update_config = update_progress.read_config()
      if recorded_update_config is None:
         update_progress.write_config(current_update_config)
      else:
         _validate_update_config(recorded_update_config, current_update_config, update_progress)

   time_vars, _ = split_vars_by_time(cube)
   vars_3d, vars_1d = split_time_vars_by_rank(cube, time_vars)
   logging.info(
      f"Updating {len(vars_1d)} 1D variable(s), {len(vars_3d)} 3D "
      f"variable(s), and the '{utils.Coords.TIME}' coordinate from "
      f'{old_total_layers} to {new_total_layers} layers'
   )

   is_radar = _compute_radar_mask(cube, new_total_layers)
   encoding = build_encoding(cube, time_chunk, xy_chunk, time_chunk_1d, xy_shard_multiplier)

   cube.attrs[CubeFormat.date_updated] = datetime.now().strftime('%d-%b-%Y %H:%M:%S')

   local_store = resolve_output_store(local_staging_dir)
   _download_store_skeleton(output_store, local_store)
   logging.info(f'Downloaded metadata skeleton from {output_store} to {local_store}')

   # Set directly rather than via to_zarr(): region writes never touch
   # root-group attrs (verified). _upload_chunk() re-uploads the root
   # zarr.json on the very first chunk below regardless.
   zarr.open_group(local_store, mode='r+', zarr_format=3).attrs[CubeFormat.date_updated] = (
      cube.attrs[CubeFormat.date_updated]
   )

   y_size = cube.sizes[utils.Coords.Y]
   x_size = cube.sizes[utils.Coords.X]

   # Resize/merge every time-indexed array up front, before any chunk is
   # rewritten -- mirrors creation's atomicity, minimizing the window where
   # arrays disagree on 'time' length.
   _prepare_array_for_update(
      progress.s3, output_store, local_store, utils.Coords.TIME, time_chunk_1d,
      old_total_layers, new_total_layers, (), is_dir=False
   )
   for var_name in vars_1d:
      _prepare_array_for_update(
         progress.s3, output_store, local_store, var_name, time_chunk_1d,
         old_total_layers, new_total_layers, (), is_dir=False
      )
   for var_name in vars_3d:
      _prepare_array_for_update(
         progress.s3, output_store, local_store, var_name, time_chunk,
         old_total_layers, new_total_layers, (y_size, x_size), is_dir=True
      )

   # Rebuild the root's consolidated block from the freshly-resized array
   # metadata. Every write path below already passes use_consolidated=False,
   # so this isn't what makes them correct -- it stops the *store* from
   # carrying a root that contradicts its own arrays (any reader opening it
   # mid-update, and any future code here that forgets the flag, would
   # otherwise see the pre-resize shapes).
   zarr.consolidate_metadata(local_store)
   logging.info(f'Re-consolidated {local_store} metadata after resizing every array')

   _write_time_coord_and_upload(
      cube, local_store, output_store, time_chunk_1d, new_total_layers,
      old_total_layers, update_progress
   )
   for var_name in vars_1d:
      _write_var_1d_and_upload(
         cube, local_store, output_store, var_name, time_chunk_1d,
         new_total_layers, num_load_workers, update_progress,
         start_layer=old_total_layers
      )
   for var_name in vars_3d:
      _write_var_3d_and_upload(
         source_cube, local_store, output_store, var_name, time_chunk, new_total_layers,
         encoding.get(var_name, {}).get(utils.OutputFormat.fill_value),
         is_radar, num_load_workers, update_progress,
         start_layer=old_total_layers, kept_idx=kept_idx
      )

   # DEFENSIVE ONLY -- not closing a known hole. Every reachable path above
   # already leaves S3's root current (_upload_chunk() re-uploads it with
   # each chunk; 'time', NO_FILL_VARS (deep_copy_cube.py), and the string
   # variables always write a real chunk for every layer). This just
   # removes the *dependence* on that -- which variables happen to declare
   # fills, and so which chunks write_empty_chunks may skip, shouldn't be
   # something this function has to reason about to guarantee its own
   # final metadata.
   #
   # Before mark_complete(), not after: the marker asserts durable S3 state
   # is good, so it must already be durable. A kill in between would leave
   # _SUCCESS next to a stale root with no way to repair it --
   # _find_incomplete_update() skips completed transitions.
   #
   # Also lands the root attrs set above (date_updated) on a resumed attempt
   # that finds every variable already done and uploads no chunk.
   zarr.consolidate_metadata(local_store)
   _s3_copy_file(
      os.path.join(local_store, ROOT_METADATA_FILE),
      f'{output_store.rstrip("/")}/{ROOT_METADATA_FILE}'
   )
   logging.info(f'Uploaded consolidated root metadata to {output_store}')

   update_progress.mark_complete()
   logging.info(f'Marked update complete ({update_progress.base}/{SUCCESS_MARKER})')

   if keep_progress_markers:
      logging.info(f'Keeping every progress marker under {update_progress.base}')
   else:
      update_progress.remove_entirely([utils.Coords.TIME] + vars_1d + vars_3d)

   logging.info(f'Removing local staging directory {local_store}')
   shutil.rmtree(local_store)

   logging.info(
      f'Done: updated {output_store} from {old_total_layers} to '
      f'{new_total_layers} layers'
   )


def deep_copy_cube_per_var_chunk(
   input_store,
   output_store,
   bucket_prefix,
   time_chunk,
   xy_chunk,
   time_chunk_1d,
   xy_shard_multiplier=1,
   local_staging_dir=None,
   num_layers=0,
   num_load_workers=None,
   progress_dir=None,
   keep_progress_markers=False,
   save_duplicate_time_granules=False,
   exclude_sensor_groups=()
):
   """Materialize `input_store` into a real zarr v3 datacube at
   `output_store`. For an s3:// `output_store`, uploads each whole zarr
   chunk to S3 as soon as it's done (see module docstring); for a local
   `output_store`, writes straight into it -- no staging dir, no per-chunk
   upload -- since there's no separate publish target to keep valid mid-run.

   Resumable when `progress_dir` is given (s3:// output only -- resumability
   relies on S3-specific existence checks that don't apply to a local
   store). Fresh-vs-resume is auto-detected from the markers themselves,
   since an AWS Batch retry resubmits the identical command line: a
   completed prior attempt short-circuits immediately, an interrupted one
   skips only what it already finished. Chunk markers' defining parameters
   are recorded and re-checked on resume, so a mismatch fails loudly
   instead of silently corrupting the store -- see
   deep_copy_cube_progress._Progress. Without `progress_dir`, behaves
   exactly as before resumability existed, including refusing to overwrite
   an existing output store.

   If `progress_dir` already marks `output_store` complete, dispatches to
   `_update_existing_cube()` instead of recreating anything -- appends any
   layers the virtual cube has gained since creation (see module docstring's
   update-path paragraph). `time_chunk`/`xy_chunk`/`time_chunk_1d`/
   `xy_shard_multiplier`/`num_layers`/`save_duplicate_time_granules` are
   ignored on that path; chunking is re-derived from the creation run's own
   recorded config and every new layer is always processed.

   Args:
      input_store (str): virtual datacube (icechunk repo) to read.
      output_store (str): destination for the deep-copy store (s3:// or
         local).
      bucket_prefix (str): S3 prefix `input_store`'s granule references
         are resolved against.
      time_chunk (int): zarr chunk size along time for 3D variables.
      xy_chunk (int): zarr chunk size along x/y for 3D variables.
      time_chunk_1d (int): zarr chunk size along time for 1D variables.
      xy_shard_multiplier (int): inner chunks per shard per spatial
         axis; 1 disables sharding.
      local_staging_dir (str): local directory writes land in before
         syncing to `output_store`. Only valid (and required) when
         `output_store` is s3://; must be unset for a local `output_store`.
      num_layers (int): cap on how many layers to process; 0 means all.
      num_load_workers (int): sizes each batch's load thread-pool (see
         _load_batch()).
      progress_dir (str): s3:// directory for resumability progress
         markers; None disables resumability. Requires an s3:// `output_store`.
      keep_progress_markers (bool): keep the progress markers around
         after a successful run instead of pruning them.
      save_duplicate_time_granules (bool): if True, also write every
         duplicated raw time value and its colliding granule URLs to a
         local JSON file (`{output_store}` basename with any trailing
         '.zarr' dropped, plus '_duplicateTime.json') when the
         duplicate-time-value check fails. False skips the write.
      exclude_sensor_groups (list of str): sensors.SensorGroup labels
         (e.g. ['S1']) whose layers are dropped from the virtual cube
         before anything is written; empty keeps every layer. Not recorded
         in run_config.json: pass the same value on update runs so the
         virtual cube's layer count is compared like-for-like with the
         existing store.
   """
   # Before any S3 work, so a bad label fails fast.
   exclude_group_ids = _parse_sensor_groups(exclude_sensor_groups)

   _cleanup_local_zarr_stores()

   is_s3_output = output_store.startswith(utils.S3_PREFIX)

   if local_staging_dir and not is_s3_output:
      raise ValueError(
         "--local-staging-dir only applies when --output-store is an s3:// "
         f"path, got {output_store}"
      )

   if is_s3_output and not local_staging_dir:
      raise ValueError(
         "--local-staging-dir is required when --output-store is an s3:// path"
      )

   validate_local_staging_dir(local_staging_dir)

   if progress_dir and not is_s3_output:
      raise ValueError(
         "--progress-dir requires an s3:// --output-store -- resumability "
         "relies on S3-specific existence checks (see _log_resume_or_fresh) "
         f"that don't apply to a local store, got --output-store={output_store}"
      )

   if progress_dir and not progress_dir.startswith(utils.S3_PREFIX):
      raise ValueError(
         f"--progress-dir must be an s3:// path so markers survive the EC2 "
         f"instance they were written from (a local directory would be lost "
         f"with the instance, which defeats the point), got {progress_dir}"
      )

   progress = _Progress.create(progress_dir, output_store) if progress_dir else None
   if progress is not None and progress.is_complete():
      logging.info(
         f'{output_store} is already marked complete '
         f'({progress.base}/{SUCCESS_MARKER}); checking for new layers to append'
      )
      if (
         time_chunk != TIME_CHUNK_VALUE or xy_chunk != X_Y_CHUNK_VALUE
         or time_chunk_1d != TIME_CHUNK_VALUE_1D
         or xy_shard_multiplier != XY_SHARD_MULTIPLIER
         or num_layers != 0 or save_duplicate_time_granules
      ):
         logging.info(
            '--time-chunk-value/--xy-chunk-value/--time-chunk-value-1d/'
            '--xy-shard-multiplier/--num-layers/--save-duplicate-time-granules '
            'are creation-only and ignored for an update -- chunking is '
            "re-derived from the creation run's recorded run_config.json, "
            'and every new layer is always processed'
         )
      _update_existing_cube(
         input_store, output_store, bucket_prefix, progress,
         local_staging_dir, num_load_workers, keep_progress_markers,
         exclude_group_ids,
      )
      return

   cube = open_virtual_cube(input_store, bucket_prefix)
   total_layers = cube.sizes[utils.Coords.TIME]
   logging.info(f'Opened virtual cube {input_store}: {total_layers} layers')

   if total_layers == 0:
      logging.info(f'{input_store} has no layers, nothing to deep-copy')
      return

   # Before total_layers is finalized, so everything downstream (--num-layers
   # cap, run_config.json, radar mask, template) sees only the kept layers.
   # 3D pixels are read from the unfiltered source_cube by kept_idx; every
   # other consumer sees the cheap filtered view (see _filtered_view()).
   source_cube = cube
   kept_idx = _kept_layer_indices(cube, exclude_group_ids)
   if kept_idx is not None:
      unfiltered_layers = total_layers
      total_layers = kept_idx.size

      if total_layers == 0:
         # Returns before any store, progress config or marker is written,
         # so a later run without the exclusion starts as a fresh creation.
         logging.warning(
            f'All {unfiltered_layers} layers of {input_store} belong to '
            f'excluded sensor group(s) {list(exclude_sensor_groups)}; no '
            f'store created at {output_store}'
         )
         return

      cube = _filtered_view(source_cube, kept_idx)

   if num_layers > 0 and num_layers < total_layers:
      logging.info(f'Limiting to first {num_layers} of {total_layers} layers (--num-layers)')
      total_layers = num_layers

   # Reconcile against (or establish) the recorded run configuration before
   # anything downstream consumes total_layers -- validate_config() can clamp
   # it back to what a prior attempt froze the output store's shape at, and
   # both _compute_radar_mask() and build_encoding() below must see the
   # clamped value.
   if progress is not None:
      run_params = {
         'time_chunk': time_chunk,
         'xy_chunk': xy_chunk,
         'time_chunk_1d': time_chunk_1d,
         'xy_shard_multiplier': xy_shard_multiplier,
         'num_layers': num_layers,
      }
      time_values = cube[utils.Coords.TIME].values
      recorded_config = progress.read_config()

      if recorded_config is None:
         progress.write_config(
            _Progress.build_config(output_store, run_params, total_layers, time_values)
         )
      else:
         total_layers = progress.validate_config(
            recorded_config,
            _Progress.build_config(output_store, run_params, total_layers),
            total_layers,
            time_values
         )

   time_vars, static_vars = split_vars_by_time(cube)
   vars_3d, vars_1d = split_time_vars_by_rank(cube, time_vars)
   logging.info(
      f'Batching over {len(vars_1d)} 1D variable(s) '
      f'({time_chunk_1d} layers/write) and {len(vars_3d)} 3D variable(s) '
      f'({time_chunk} layers/write)'
   )

   # Shared across every RADAR_ONLY_VARS variable -- same missing-ness.
   is_radar = _compute_radar_mask(cube, total_layers)
   logging.info(
      f'{np.count_nonzero(is_radar)} of {total_layers} layers are radar '
      'granules (see RADAR_GROUP_IDS)'
   )

   encoding = build_encoding(
      cube, time_chunk, xy_chunk, time_chunk_1d,
      xy_shard_multiplier
   )

   cube.attrs[CubeFormat.date_updated] = datetime.now().strftime('%d-%b-%Y %H:%M:%S')

   # With resumability on, a retry finding an already-populated store is
   # expected, not an error -- the strict refuse-to-overwrite guard would
   # break exactly the case it's meant to protect.
   if progress is not None:
      _log_resume_or_fresh(progress.s3, output_store)
   else:
      resolve_output_store(output_store)

   local_store = resolve_output_store(local_staging_dir) if local_staging_dir else output_store

   # compute=False defers pixel writes for dask-backed variables (time/x/y
   # coords are always written for real here); mode='r+' below requires
   # every variable already declared, hence templating all of them up
   # front. safe_chunks=False: the virtual cube's per-granule (chunk=1)
   # dask chunking doesn't match encoding's larger time_chunk, which
   # xarray's parallel-write safety check would otherwise flag -- moot here
   # since compute=False never executes the write, only declares metadata.
   template = xr.merge([
      cube[time_vars].isel({utils.Coords.TIME: slice(0, total_layers)}),
      cube[static_vars]
   ])
   _reset_write_encoding(template)
   template.to_zarr(
      local_store,
      mode='w',
      compute=False,
      encoding=encoding,
      zarr_format=3,
      consolidated=False,
      safe_chunks=False
   )
   logging.info(f'Created local template store at {local_store}')

   # mid_date is microsecond-uniquified by construction (see the input
   # cube's own 'time' attrs) -- any duplicate here means some position
   # never actually got a real value (zarr's raw int fill decodes back to
   # a real-looking date once CF-interpreted, silently). Read raw ints via
   # zarr directly rather than through xr.open_zarr, to avoid re-triggering
   # CF datetime decoding. Checked every attempt, not gated by the skeleton
   # marker below -- a corrupted write must never be silently republished
   # or marked done.
   written_time = zarr.open_group(local_store, mode='r', zarr_format=3)[utils.Coords.TIME][:]
   num_unique_time = np.unique(written_time).size
   if num_unique_time != total_layers:
      duplicate_time_granules_file = None
      if save_duplicate_time_granules:
         output_basename = os.path.basename(output_store.rstrip('/'))
         if output_basename.endswith('.zarr'):
            output_basename = output_basename[:-len('.zarr')]
         duplicate_time_granules_file = f'{output_basename}_duplicateTime.json'

      _log_duplicate_time_granules(cube, written_time, duplicate_time_granules_file)
      raise RuntimeError(
         f"{local_store}'s '{utils.Coords.TIME}' coordinate has "
         f'{total_layers - num_unique_time} duplicate value(s) after '
         f'materializing locally out of {total_layers} -- mid_date is '
         f'microsecond-uniquified and should never collide. Refusing to '
         f'upload or mark the skeleton done; some positions were likely '
         f'never actually written. See the logged duplicate-time details '
         f'above for the specific granules involved.'
      )

   # template's chunk-manifest bookkeeping is non-trivial and unused below
   # (later code re-derives batches from `cube` directly) -- free it now.
   del template
   gc.collect()

   static_batch = cube[static_vars].load()
   _reset_write_encoding(static_batch)
   static_batch.to_zarr(local_store, mode='r+', zarr_format=3, consolidated=False)
   logging.info(f'Wrote {len(static_vars)} static variable(s) to {local_store}')

   if is_s3_output:
      # Skeleton (root+array zarr.json + coord/static data) never changes
      # again, but S3 needs it before any chunk lands so a mid-run reader
      # finds valid metadata (unwritten chunks read as fill_value). Not
      # needed for a local output_store -- already the final store,
      # consolidated once at the end instead (see below).
      #
      # Gated on the skeleton marker, not just is_s3_output: local_store was
      # just rebuilt from scratch this attempt (may be a fresh EC2
      # instance), but if a prior attempt already uploaded this exact
      # skeleton, redoing it would overwrite time/x/y coordinate data every
      # chunk upload since has depended on staying put. Without
      # --progress-dir there's no resumability concept, so always upload,
      # as before.
      if progress is not None and progress.skeleton_is_done():
         logging.info(
            f'Skeleton already uploaded to {output_store} by a prior '
            'attempt -- skipping re-upload'
         )
      else:
         zarr.consolidate_metadata(local_store)
         _s3_copy(local_store, output_store)
         logging.info(f'Uploaded store skeleton to {output_store}')
         if progress is not None:
            progress.mark_skeleton_done()

   for var_name in vars_1d:
      _write_var_1d_and_upload(
         cube, local_store, output_store, var_name, time_chunk_1d, total_layers,
         num_load_workers, progress
      )

   for var_name in vars_3d:
      # Only floats get a CF fill under build_encoding()'s convention
      # (ints use 'missing_value'; _fill_nan_in_place() no-ops for them).
      _write_var_3d_and_upload(
         source_cube, local_store, output_store, var_name, time_chunk, total_layers,
         encoding.get(var_name, {}).get(utils.OutputFormat.fill_value),
         is_radar, num_load_workers, progress, kept_idx=kept_idx
      )

   if not is_s3_output:
      # Local output skipped the per-chunk consolidate _upload_chunk() would
      # otherwise have done -- do it once now that every write is in.
      zarr.consolidate_metadata(local_store)
      logging.info(f'Consolidated metadata at {local_store}')

   if progress is not None:
      # Marked complete BEFORE pruning, so an interrupted prune still leaves
      # the store recognizable as finished on the next attempt.
      progress.mark_complete()
      logging.info(f'Marked {output_store} complete ({progress.base}/{SUCCESS_MARKER})')

      if keep_progress_markers:
         logging.info(f'Keeping every progress marker under {progress.base}')
      else:
         progress.prune_var_markers(vars_1d + vars_3d)

   if local_staging_dir:
      logging.info(f'Removing local staging directory {local_store}')
      shutil.rmtree(local_store)

   logging.info(f'Done: deep-copied {total_layers} layers to {output_store}')


if __name__ == '__main__':
   import argparse

   start_time = time.time()

   parser = argparse.ArgumentParser(
      description="""
      Materialize a virtual ITS_LIVE datacube (icechunk repo built by
      virtual_itslive_cube_per_chunk.py) into a real Zarr v3 datacube. For
      an s3:// --output-store, uploads each whole zarr chunk to S3 as soon
      as it's written locally. For a local --output-store, writes directly
      into it instead (no staging, no per-chunk upload). See this module's
      docstring for the rationale.

      If --progress-dir already marks --output-store complete, the same
      command line instead appends any layers the virtual cube has gained
      since creation -- no separate update script or extra flags needed.
      See this module's docstring for the update path's rationale and
      resumability model.

      Usage example:
      python src/deep_copy_cube_per_var_chunk.py \
         --input-store my_virtual_cube.icechunk \
         --output-store s3://its-live-data/path/to/my_deep_copy_cube.zarr \
         --local-staging-dir /local/scratch/my_deep_copy_cube.zarr \
         --progress-dir s3://its-live-data/path/to/deep_copy_progress

      # Local output (e.g. for dev/testing) -- writes directly, no staging:
      python src/deep_copy_cube_per_var_chunk.py \
         --input-store my_virtual_cube.icechunk \
         --output-store my_deep_copy_cube.zarr
      """,
      formatter_class=argparse.RawDescriptionHelpFormatter
   )
   parser.add_argument(
      '--input-store',
      type=str,
      required=True,
      help='Path to the virtual cube icechunk repository (s3:// or local).'
   )
   parser.add_argument(
      '--output-store',
      type=str,
      required=True,
      help='Path to write the deep-copy Zarr v3 store to (s3:// or local). '
         'A local path writes directly, without --local-staging-dir or '
         '--progress-dir (see those flags\' help).'
   )
   parser.add_argument(
      '--bucket',
      type=str,
      default='s3://its-live-data/',
      help='S3 URL prefix the virtual chunk container resolves granule '
         'references against [%(default)s]'
   )
   parser.add_argument(
      '--time-chunk-value',
      type=int,
      default=TIME_CHUNK_VALUE,
      help='Chunk size along time for 3D (time, y, x) variables. Each write '
         'for a 3D variable materializes half this many layers '
         '[%(default)d].'
   )
   parser.add_argument(
      '--xy-chunk-value',
      type=int,
      default=X_Y_CHUNK_VALUE,
      help='Chunk size along x/y for 3D (time, y, x) variables [%(default)d].'
   )
   parser.add_argument(
      '--time-chunk-value-1d',
      type=int,
      default=TIME_CHUNK_VALUE_1D,
      help='Chunk size for 1D (time,) variables [%(default)d].'
   )
   parser.add_argument(
      '--xy-shard-multiplier',
      type=int,
      default=XY_SHARD_MULTIPLIER,
      help='Number of --xy-chunk-value-sized inner chunks grouped into one '
         'shard per spatial axis, for 3D (time,y,x) variables [%(default)d]. '
         'A value of 1 disables sharding.'
   )
   parser.add_argument(
      '--local-staging-dir',
      type=str,
      default=None,
      help='Local directory every write lands in before being synced to '
         '--output-store one whole zarr chunk at a time. Required when '
         '--output-store is s3://; must be omitted for a local '
         '--output-store, which is written to directly. Must be a real '
         'local filesystem path -- an s3:// value is rejected.'
   )
   parser.add_argument(
      '-n', '--num-layers',
      type=int,
      default=0,
      help='Only materialize the first N layers of the virtual cube '
         '[%(default)d meaning to process all layers].'
   )
   parser.add_argument(
      '--num-load-workers',
      type=int,
      default=32,
      help='Thread-pool size for each batch .load() call (each granule is '
         'one dask task, chunk size 1 along "time" in the virtual cube, so '
         'this bounds how many granules get fetched/decompressed '
         'concurrently). Unset (the default) leaves dask\'s own default in '
         'effect (CPU core count).'
   )
   parser.add_argument(
      '--progress-dir',
      type=str,
      default=None,
      help='s3:// directory to keep progress markers in, which enables '
         'resuming an interrupted run (e.g. after an AWS Batch spot '
         'termination) instead of rebuilding the whole cube. Kept out of '
         '--output-store on purpose so the published cube carries none of '
         'this bookkeeping; markers go under '
         '{--progress-dir}/{output store name}/, so one shared directory '
         'can serve a whole batch of cubes. Unset (the default) disables '
         'resumability and restores the usual refuse-to-overwrite guard on '
         '--output-store. Requires an s3:// --output-store -- not supported '
         'for a local one. Also gates update-detection: if these markers '
         'already show --output-store complete, this same command line '
         'appends any new layers instead of recreating the store.'
   )
   parser.add_argument(
      '--keep-progress-markers',
      action='store_true',
      help='Keep every per-variable/per-chunk progress marker after a '
         'successful run instead of pruning them down to just _SUCCESS and '
         'run_config.json (useful to inspect which chunks were '
         'radar-skipped vs. written). No effect without --progress-dir '
         '[%(default)s].'
   )
   parser.add_argument(
      '--save-duplicate-time-granules',
      action='store_true',
      help='If given, also write every duplicated raw "time" value and its '
         'colliding granule URLs as JSON ({time value: [granule url, '
         '...]}), in addition to the logged detail, if the '
         'duplicate-time-value check fails. Written locally to '
         '--output-store\'s basename with any trailing ".zarr" dropped, '
         'plus "_duplicateTime.json" [%(default)s].'
   )

   parser.add_argument(
      '--exclude-sensor-groups',
      type=json.loads,
      default=[],
      help='JSON list of sensor group labels (sensors.SensorGroup.label, '
         'e.g. \'["S1"]\') whose layers are dropped from the virtual cube '
         'before deep-copying. Not recorded in run_config.json: '
         'also applied on the update path (when --progress-dir marks '
         '--output-store complete) so layer counts are compared '
         'like-for-like. A retry or update must pass the same value. If every layer is excluded, no store is created. '
         '[%(default)s meaning to keep all layers].'
   )

   args = parser.parse_args()
   logging.info(f'Command: {sys.argv}')
   logging.info(f'Using command-line arguments: {args}')

   deep_copy_cube_per_var_chunk(
      args.input_store,
      args.output_store,
      args.bucket,
      args.time_chunk_value,
      args.xy_chunk_value,
      args.time_chunk_value_1d,
      args.xy_shard_multiplier,
      args.local_staging_dir,
      args.num_layers,
      args.num_load_workers,
      args.progress_dir,
      args.keep_progress_markers,
      args.save_duplicate_time_granules,
      args.exclude_sensor_groups
   )

   elapsed_time = time.time() - start_time
   logging.info(f'Total runtime: {elapsed_time:.1f}s ({elapsed_time/60:.2f} min)')
   logging.info('Done')
