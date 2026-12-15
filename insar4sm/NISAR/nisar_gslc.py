#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""NISAR L2 GSLC access: only the AOI window of each granule is read remotely (no full download).

NASA Earthdata credentials are needed (earthaccess reads them from ~/.netrc, or asks once).
"""
from __future__ import annotations
import os
import re
import time
import numpy as np
import pandas as pd
import geopandas as gpd
import h5py
import earthaccess

from insar4sm.geocoded_stack import (aoi_grid, select_complete_dates, mosaic_sources,
                                     dem_on_grid, local_incidence_angle, save_stack)

GSLC_SHORT_NAME = 'NISAR_L2_GSLC_PROVISIONAL_V1'
FREQ_A_GROUP = '/science/LSAR/GSLC/grids/frequencyA'
ORBIT_GROUP = '/science/LSAR/GSLC/metadata/orbit'
IDENTIFICATION_GROUP = '/science/LSAR/identification'
MASK_INVALID_VALUES = (0, 255)
# e.g. NISAR_L2_PR_GSLC_023_066_D_067_2005_DHDH_A_20260618T185214_20260618T185249_P05023_N_F_J_001
NATIVE_ID_RE = re.compile(r'^NISAR_L2_PR_GSLC_\d{3}_(?P<track>\d{3})_(?P<dir>[AD])_(?P<frame>\d{3})_\w{4}_\w{4}_[A-Z]_'
                          r'(?P<start>\d{8}T\d{6})_\d{8}T\d{6}_(?P<crid>[A-Z]\d+)_[A-Z]_[A-Z]_[A-Z]_(?P<counter>\d{3})$')
FSSPEC_CONFIG = {'cache_type': 'background', 'block_size': 8 * 1024 * 1024}


def search_gslc(AOI_File:str, time_start:str, time_end:str)->dict:
    """Finds the NISAR GSLC granules over the AOI, keeping the latest version of each acquisition.

    Args:
        AOI_File (str): path of vector AOI file
        time_start (str): start datetime (YYYYMMDDTHHMMSS, UTC)
        time_end (str): end datetime (YYYYMMDDTHHMMSS, UTC)

    Returns:
        dict: {track (e.g. '066D'): {date (YYYYMMDD): {frame: earthaccess result}}}
    """
    bounds = tuple(gpd.read_file(AOI_File).to_crs(epsg=4326).total_bounds)
    results = earthaccess.search_data(short_name = GSLC_SHORT_NAME,
                                      bounding_box = bounds,
                                      temporal = (pd.to_datetime(time_start).isoformat(), pd.to_datetime(time_end).isoformat()))

    # reprocessed acquisitions come back once per version (CRID): keep the highest one
    latest = {}
    for result in results:
        m = NATIVE_ID_RE.match(result['meta']['native-id'])
        if m is None:
            print('Skipping granule with unexpected name: {}'.format(result['meta']['native-id']))
            continue
        key = (m['track'] + m['dir'], m['frame'], m['start'])
        version = (m['crid'][0], int(m['crid'][1:]), int(m['counter']))
        if key not in latest or version > latest[key][0]:
            latest[key] = (version, result)

    tracks = {}
    for (track, frame, start), (_, result) in latest.items():
        tracks.setdefault(track, {}).setdefault(start[:8], {})[frame] = result
    return tracks


def read_gslc_window(result, x:np.array, y:np.array, epsg:int|None, pol:str = 'HH', n_tries:int = 3)->dict:
    """Reads the part of a GSLC granule that falls on a map grid, without downloading the granule.

    Args:
        result: one earthaccess search result
        x (np.array): x pixel centres of the grid, or None to only read the granule lattice
        y (np.array): y pixel centres of the grid, or None to only read the granule lattice
        epsg (int | None): EPSG code of the grid
        pol (str, optional): polarization. Defaults to 'HH'.
        n_tries (int, optional): attempts before giving up on network errors. Defaults to 3.

    Returns:
        dict: chip (complex, NaN outside the granule or masked), acquisition datetime, frequency (GHz), orbit state vectors and the granule lattice (epsg, x0, dx, y0, dy)
    """
    url = result.data_links(access='external')[0]
    for attempt in range(n_tries):
        try:
            fs = earthaccess.get_fsspec_https_session()
            with fs.open(url, **FSSPEC_CONFIG) as fh, h5py.File(fh, 'r') as f:
                grid = f[FREQ_A_GROUP]
                out = {'epsg': int(grid['projection'][()]),
                       'x0': float(grid['xCoordinates'][0]), 'dx': float(grid['xCoordinateSpacing'][()]),
                       'y0': float(grid['yCoordinates'][0]), 'dy': float(grid['yCoordinateSpacing'][()]),
                       'datetime': str(pd.to_datetime(f[IDENTIFICATION_GROUP]['zeroDopplerStartTime'][()].decode())),
                       'freq_GHz': float(grid['centerFrequency'][()]) / 1e9,
                       'orbit_time': f[ORBIT_GROUP]['time'][()],
                       'orbit_pos': f[ORBIT_GROUP]['position'][()],
                       'orbit_vel': f[ORBIT_GROUP]['velocity'][()]}
                if x is None:
                    return out
                if out['epsg'] != epsg:
                    raise ValueError('Granule {} is in EPSG:{}, the track grid in EPSG:{}'.format(
                        result['meta']['native-id'], out['epsg'], epsg))

                # grid pixel -> granule pixel; frames of a track share one lattice
                cols = (x - out['x0']) / out['dx']
                rows = (y - out['y0']) / out['dy']
                if np.max(np.abs(cols - np.round(cols))) > 0.01 or np.max(np.abs(rows - np.round(rows))) > 0.01:
                    raise ValueError('Granule {} is not on the lattice of the track grid'.format(result['meta']['native-id']))
                cols, rows = np.round(cols).astype(int), np.round(rows).astype(int)
                in_x = (cols >= 0) & (cols < grid['xCoordinates'].shape[0])
                in_y = (rows >= 0) & (rows < grid['yCoordinates'].shape[0])

                chip = np.full((len(y), len(x)), np.nan + 1j * np.nan, dtype=np.complex64)
                if in_x.any() and in_y.any():
                    r0, r1 = rows[in_y].min(), rows[in_y].max() + 1
                    c0, c1 = cols[in_x].min(), cols[in_x].max() + 1
                    data = grid[pol][r0:r1, c0:c1].astype(np.complex64)
                    if 'mask' in grid:
                        data[np.isin(grid['mask'][r0:r1, c0:c1], MASK_INVALID_VALUES)] = np.nan
                    data[data == 0] = np.nan
                    chip[np.ix_(in_y, in_x)] = data
                out['chip'] = chip
                return out
        except (OSError, RuntimeError) as err:
            print('  attempt {} failed for {}: {}'.format(attempt + 1, result['meta']['native-id'], err))
            time.sleep(10 * (attempt + 1))
    raise RuntimeError('Could not read {}'.format(result['meta']['native-id']))


def build_nisar_stacks(AOI_File:str, time_start:str, time_end:str, out_dir:str, dem_file:str, margin_m:float, pol:str = 'HH', min_acquisitions:int = 5)->list:
    """Builds one geocoded SLC stack file per NISAR track that covers the AOI.

    Frames of the same pass that both cover the AOI are mosaicked. Read windows are cached
    in out_dir/chips, so an interrupted run continues where it stopped.

    Args:
        AOI_File (str): path of vector AOI file
        time_start (str): start datetime (YYYYMMDDTHHMMSS, UTC)
        time_end (str): end datetime (YYYYMMDDTHHMMSS, UTC)
        out_dir (str): output directory
        dem_file (str): DEM with ellipsoidal heights (see geocoded_stack.get_dem)
        margin_m (float): margin around the AOI in meters (at least the soil moisture grid size)
        pol (str, optional): polarization. Defaults to 'HH'.
        min_acquisitions (int, optional): tracks with fewer complete acquisitions are skipped. Defaults to 5.

    Returns:
        list: paths of the saved stack files
    """
    chips_dir = os.path.join(out_dir, 'chips')
    os.makedirs(chips_dir, exist_ok=True)
    stack_files = []

    for track, dates in sorted(search_gslc(AOI_File, time_start, time_end).items()):
        kept_dates, frames = select_complete_dates({date: set(by_frame) for date, by_frame in dates.items()})
        print('NISAR track {}: {} acquisitions, {} with all frames {}'.format(track, len(dates), len(kept_dates), frames))
        if len(kept_dates) < min_acquisitions:
            print('  skipped, fewer than {} acquisitions'.format(min_acquisitions))
            continue

        # grid on the native lattice of the track, taken from its first granule
        grid_file = os.path.join(chips_dir, 'grid_{}.npz'.format(track))
        if not os.path.exists(grid_file):
            lattice = read_gslc_window(dates[kept_dates[0]][frames[0]], None, None, None)
            x, y = aoi_grid(AOI_File, lattice['epsg'], lattice['x0'], lattice['dx'], lattice['y0'], lattice['dy'], margin_m)
            np.savez(grid_file, x=x, y=y, epsg=lattice['epsg'])
        with np.load(grid_file) as grid:
            x, y, epsg = grid['x'], grid['y'], int(grid['epsg'])

        chips = {}
        for date in kept_dates:
            for frame in frames:
                result = dates[date][frame]
                chip_file = os.path.join(chips_dir, result['meta']['native-id'] + '.npz')
                if not os.path.exists(chip_file):
                    t0 = time.time()
                    window = read_gslc_window(result, x, y, epsg, pol)
                    np.savez(chip_file, **window)
                    print('  {} frame {} read in {:.0f} s'.format(date, frame, time.time() - t0))
                with np.load(chip_file) as data:
                    chips[(date, frame)] = {key: data[key] for key in data.files}

        source_stacks = [np.stack([chips[(date, frame)]['chip'] for date in kept_dates]) for frame in frames]
        slc, source_index = mosaic_sources(source_stacks)
        print('  {:.1f}% of the AOI grid has data on every date'.format(100 * np.mean(source_index >= 0)))

        first = chips[(kept_dates[0], frames[0])]
        hgt = dem_on_grid(dem_file, x, y, epsg)
        inc = local_incidence_angle(x, y, epsg, hgt, first['orbit_time'], first['orbit_pos'], first['orbit_vel'])
        stack_file = os.path.join(out_dir, 'NISAR_{}.npz'.format(track))
        save_stack(stack_file, slc, [pd.Timestamp(str(chips[(date, frames[0])]['datetime'])) for date in kept_dates],
                   x, y, epsg, inc, hgt, float(first['freq_GHz']), 'NISAR', track)
        stack_files.append(stack_file)

    return stack_files


# ============================================================================
# BEGIN ADDITIONS: NISAR coverage-based batch execution (Java integration)
# The original functions above remain unchanged. Java owns batch selection,
# lifetime and cleanup. Only the acquisition function below accesses Earthdata.
# ============================================================================


def _bounded_batch_grid(x, y, seed_x, seed_y, max_grid_pixels):
    """Shrink the requested native lattice around the seed, never resample it."""
    if min(len(x), len(y), len(seed_x), len(seed_y)) < 2:
        raise ValueError('Empty or degenerate NISAR grid')
    if len(seed_x) * len(seed_y) > max_grid_pixels:
        raise ValueError('Seed AOI grid alone exceeds max_grid_pixels')

    def seed_span(axis, seed_axis):
        indices = _local_nisar_indices(axis, seed_axis)
        if np.any(indices < 0) or not np.all(np.diff(indices) == 1):
            raise ValueError('Batch lattice does not contain the seed grid')
        return int(indices[0]), int(indices[-1]) + 1

    x0, x1 = seed_span(x, seed_x)
    y0, y1 = seed_span(y, seed_y)
    if len(x) * len(y) <= max_grid_pixels:
        return x, y

    # Retain as much of the requested expansion as possible at a common
    # fraction on all four sides. The seed and its margin are always retained.
    scale = 1_000_000

    def bounds(fraction):
        return (x0 - x0 * fraction // scale,
                x1 + (len(x) - x1) * fraction // scale,
                y0 - y0 * fraction // scale,
                y1 + (len(y) - y1) * fraction // scale)

    low, high = 0, scale
    while low < high:
        mid = (low + high + 1) // 2
        a, b, c, d = bounds(mid)
        if (b - a) * (d - c) <= max_grid_pixels:
            low = mid
        else:
            high = mid - 1
    a, b, c, d = bounds(low)
    return x[a:b], y[c:d]


def acquire_nisar_batch_windows(AOI_File: str, time_start: str, time_end: str,
                                batch_AOI_File: str, out_dir: str,
                                margin_m: float, pol: str = 'HH',
                                min_acquisitions: int = 5,
                                max_grid_pixels: int = 4_000_000) -> list:
    """Acquire reusable GSLC windows for a Java-selected batch geometry.

    Search around the seed AOI, but read a wider, explicitly bounded local
    window from each selected granule. The actual saved pixels, not the
    remote granule footprint, determine reuse. Returns local NPZ paths.
    Use a fresh directory per batch; no global or persistent cache is created.
    """
    import tempfile

    if margin_m < 0 or min_acquisitions < 1 or max_grid_pixels < 1:
        raise ValueError('Invalid batch acquisition parameters')
    if pol not in ('HH', 'HV', 'VH', 'VV'):
        raise ValueError('Unsupported polarization')
    seed = gpd.read_file(AOI_File).to_crs(epsg=4326)
    batch = gpd.read_file(batch_AOI_File).to_crs(epsg=4326)
    if seed.empty or batch.empty or not batch.geometry.union_all().covers(seed.geometry.union_all()):
        raise ValueError('Batch geometry must cover the seed AOI')
    os.makedirs(out_dir, exist_ok=True)
    paths = []
    for track, dates in sorted(search_gslc(AOI_File, time_start, time_end).items()):
        kept_dates, frames = select_complete_dates({d: set(v) for d, v in dates.items()})
        if len(kept_dates) < min_acquisitions or not frames:
            continue
        lattice = read_gslc_window(dates[kept_dates[0]][frames[0]], None, None, None, pol)
        x, y = aoi_grid(batch_AOI_File, lattice['epsg'], lattice['x0'], lattice['dx'],
                        lattice['y0'], lattice['dy'], margin_m)
        from insar4sm.java_service_integration.progress import event

        seed_x, seed_y = aoi_grid(AOI_File, lattice['epsg'], lattice['x0'],
                                  lattice['dx'], lattice['y0'], lattice['dy'], margin_m)
        requested_pixels = len(x) * len(y)
        event('sar', 'RUNNING', phase='BATCH_GRID_REQUESTED',
              columnCount=len(x), rowCount=len(y),
              requestedPixelCount=requested_pixels,
              seedPixelCount=len(seed_x) * len(seed_y),
              maximumPixelCount=max_grid_pixels)
        x, y = _bounded_batch_grid(x, y, seed_x, seed_y, max_grid_pixels)
        event('sar', 'RUNNING',
              phase=('BATCH_GRID_REDUCED' if len(x) * len(y) < requested_pixels
                     else 'BATCH_GRID_ACCEPTED'),
              columnCount=len(x), rowCount=len(y),
              totalPixelCount=len(x) * len(y),
              requestedPixelCount=requested_pixels,
              maximumPixelCount=max_grid_pixels)
        event('sar', 'RUNNING', phase='BATCH_TRACK_READY',
              acquisitionCount=len(kept_dates), frameCount=len(frames))
        for date in kept_dates:
            for frame in frames:
                result = dates[date][frame]
                native_id = result['meta']['native-id']
                path = os.path.join(out_dir, native_id + '_' + pol + '.npz')
                # Never silently reuse a chip with a different spatial grid.
                if os.path.exists(path):
                    with np.load(path, allow_pickle=False) as old:
                        if (str(old['native_id']) != native_id or str(old['polarization']) != pol
                                or int(old['epsg']) != lattice['epsg']
                                or not np.array_equal(old['x'], x) or not np.array_equal(old['y'], y)
                                or old['chip'].shape != (len(y), len(x))):
                            raise ValueError('Existing batch window is incompatible: ' + native_id)
                else:
                    window = read_gslc_window(result, x, y, lattice['epsg'], pol)
                    fd, tmp = tempfile.mkstemp(suffix='.npz', dir=out_dir)
                    os.close(fd)
                    try:
                        np.savez_compressed(tmp, **window, x=x, y=y, native_id=native_id,
                                            track=track, frame=frame, date=date, polarization=pol)
                        os.replace(tmp, path)
                    finally:
                        if os.path.exists(tmp):
                            os.unlink(tmp)
                paths.append(path)
                event('sar', 'RUNNING', phase='BATCH_WINDOW_READY',
                      chipCount=len(paths), totalPixelCount=len(x) * len(y))
    return paths


def _local_nisar_indices(axis: np.ndarray, requested: np.ndarray) -> np.ndarray:
    """Map requested pixel centres to stored indices; -1 means unavailable."""
    if len(axis) < 2 or not np.all(np.isfinite(axis)):
        raise ValueError('Invalid local GSLC axis')
    step = float(axis[1] - axis[0])
    if step == 0 or not np.allclose(np.diff(axis), step, rtol=0, atol=abs(step)*1e-6):
        raise ValueError('Invalid local GSLC lattice')
    positions = (requested - axis[0]) / step
    indices = np.rint(positions).astype(np.int64)
    if np.any(np.abs(positions - indices) > 0.01):
        raise ValueError('Incompatible local GSLC lattice')
    return np.where((indices >= 0) & (indices < len(axis)), indices, -1)


def read_local_gslc_window(chip_file: str, x: np.ndarray, y: np.ndarray,
                           epsg: int, pol: str = 'HH') -> dict:
    """Read an AOI window from an acquired batch NPZ. Never accesses the network."""
    with np.load(chip_file, allow_pickle=False) as data:
        if int(data['epsg']) != epsg or str(data['polarization']) != pol:
            raise ValueError('Incompatible local GSLC CRS or polarization')
        cols = _local_nisar_indices(data['x'], x)
        rows = _local_nisar_indices(data['y'], y)
        valid_x, valid_y = cols >= 0, rows >= 0
        chip = np.full((len(y), len(x)), np.nan + 1j*np.nan, dtype=np.complex64)
        source = data['chip']
        if source.shape != (len(data['y']), len(data['x'])):
            raise ValueError('Invalid local GSLC chip shape')
        if valid_x.any() and valid_y.any():
            chip[np.ix_(valid_y, valid_x)] = source[np.ix_(rows[valid_y], cols[valid_x])]
        out = {k: data[k] for k in ('datetime', 'freq_GHz', 'orbit_time', 'orbit_pos', 'orbit_vel')}
        out['chip'] = chip
        return out


def _iter_local_nisar_mosaics(AOI_File: str, chip_files: list, time_start: str,
                              time_end: str, margin_m: float, pol: str,
                              min_acquisitions: int):
    """Build candidate track mosaics using the original same-source/date rule."""
    start, end = pd.to_datetime(time_start, utc=True), pd.to_datetime(time_end, utc=True)
    if start >= end or margin_m < 0 or min_acquisitions < 1:
        raise ValueError('Invalid local stack parameters')
    tracks = {}
    for path in chip_files:
        with np.load(path, allow_pickle=False) as data:
            if str(data['polarization']) != pol:
                continue
            stamp = pd.to_datetime(str(data['datetime']), utc=True)
            if not start <= stamp <= end:
                continue
            track, date, frame = (str(data[k]) for k in ('track', 'date', 'frame'))
            frames = tracks.setdefault(track, {}).setdefault(date, {})
            if frame in frames and frames[frame] != path:
                raise ValueError('Duplicate local acquisition/frame')
            frames[frame] = path
    for track, dates in sorted(tracks.items()):
        kept_dates, frames = select_complete_dates({d: set(v) for d, v in dates.items()})
        if len(kept_dates) < min_acquisitions or not frames:
            continue
        with np.load(dates[kept_dates[0]][frames[0]], allow_pickle=False) as first:
            epsg = int(first['epsg'])
            x, y = aoi_grid(AOI_File, epsg, float(first['x0']), float(first['dx']),
                            float(first['y0']), float(first['dy']), margin_m)
        if len(x) < 2 or len(y) < 2:
            continue
        chips = {(date, frame): read_local_gslc_window(dates[date][frame], x, y, epsg, pol)
                 for date in kept_dates for frame in frames}
        first = chips[(kept_dates[0], frames[0])]
        if any(not np.isclose(float(c['freq_GHz']), float(first['freq_GHz']), rtol=1e-8, atol=0)
               for c in chips.values()):
            raise ValueError('Incompatible GSLC frequencies')
        slc, source_index = mosaic_sources([
            np.stack([chips[(date, frame)]['chip'] for date in kept_dates]) for frame in frames])
        # Coverage of stored windows is independent of scientific NoData values.
        stored_coverage = np.zeros((len(y), len(x)), dtype=bool)
        for frame in frames:
            frame_coverage = np.ones_like(stored_coverage)
            for date in kept_dates:
                with np.load(dates[date][frame], allow_pickle=False) as data:
                    cols = _local_nisar_indices(data['x'], x) >= 0
                    rows = _local_nisar_indices(data['y'], y) >= 0
                    frame_coverage &= rows[:, None] & cols[None, :]
            stored_coverage |= frame_coverage
        yield track, x, y, epsg, kept_dates, frames, chips, slc, source_index, stored_coverage


def assess_local_nisar_coverage(AOI_File: str, chip_files: list, time_start: str,
                                time_end: str, margin_m: float, pol: str = 'HH',
                                min_acquisitions: int = 5) -> list:
    """Report stored-window coverage and valid-pixel statistics separately.

    All requested grid positions must be stored for every selected date
    using a consistent frame. Scientific NoData does not determine reuse.
    This is SAR coverage only, not DEM/ERA5 or dry-acquisition validation.
    """
    reports = []
    for track, x, y, epsg, dates, frames, chips, slc, source, stored_coverage in _iter_local_nisar_mosaics(
            AOI_File, chip_files, time_start, time_end, margin_m, pol, min_acquisitions):
        valid = int(np.count_nonzero(source >= 0))
        total = int(source.size)
        reports.append({'trackId': track, 'epsg': epsg, 'polarization': pol,
                        'acquisitionDates': [str(chips[(d, frames[0])]['datetime']) for d in dates],
                        'totalPixelCount': total, 'validPixelCount': valid,
                        'coveragePercent': 100.0 * valid / total,
                        'storedPixelCount': int(np.count_nonzero(stored_coverage)),
                        'fullyCovered': bool(stored_coverage.all())})
    return reports


def build_nisar_stacks_from_existing_data(AOI_File: str, time_start: str, time_end: str,
                                          out_dir: str, dem_file: str, margin_m: float,
                                          chip_files: list, pol: str = 'HH',
                                          min_acquisitions: int = 5) -> list:
    """Build AOI-specific stacks only from explicit local GSLC files and DEM.

    No remote calls, no acquisition fallback, and no deletion of batch data.
    Tracks with incomplete stored-window coverage are skipped.
    Java must validate local DEM/ERA5 coverage and assess dry acquisitions.
    """
    import tempfile
    if not os.path.isfile(dem_file):
        raise FileNotFoundError('Local DEM is required')
    os.makedirs(out_dir, exist_ok=True)
    stack_files = []
    for track, x, y, epsg, dates, frames, chips, slc, source, stored_coverage in _iter_local_nisar_mosaics(
            AOI_File, chip_files, time_start, time_end, margin_m, pol, min_acquisitions):
        if not stored_coverage.all():
            continue
        first = chips[(dates[0], frames[0])]
        hgt = dem_on_grid(dem_file, x, y, epsg)
        inc = local_incidence_angle(x, y, epsg, hgt, first['orbit_time'], first['orbit_pos'], first['orbit_vel'])
        path = os.path.join(out_dir, 'NISAR_{}.npz'.format(track))
        fd, tmp = tempfile.mkstemp(suffix='.npz', dir=out_dir)
        os.close(fd)
        try:
            save_stack(tmp, slc, [pd.Timestamp(str(chips[(d, frames[0])]['datetime'])) for d in dates],
                       x, y, epsg, inc, hgt, float(first['freq_GHz']), 'NISAR', track)
            os.replace(tmp, path)
        finally:
            if os.path.exists(tmp):
                os.unlink(tmp)
        stack_files.append(path)
    return stack_files

# ============================================================================
# END ADDITIONS: NISAR coverage-based batch execution (Java integration)
# ============================================================================


