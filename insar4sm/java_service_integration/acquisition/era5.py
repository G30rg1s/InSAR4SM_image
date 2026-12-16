"""ERA5-Land acquisition for Java Service Integration."""

import hashlib

from datetime import timedelta

from ..configuration import (
    ROOT,
    FORMAT,
    PRECIPITATION_HISTORY_DAYS,
    validate_aoi_code,
    validate_period,
    parse_datetime,
    shared_file,
    shared_directory
)

from ..progress import event, utc_now


ERA5_VARIABLES = (
    "volumetric_soil_water_layer_1",
    "total_precipitation",
    "skin_temperature"
)

REQUIRED_VARIABLES = (
    "swvl1",
    "tp",
    "skt"
)

ERA5_SOURCE = "Copernicus Climate Data Store"

ERA5_PRODUCT = "ERA5-Land"


class ERA5ValidationError(ValueError):
    """Invalid or incomplete ERA5-Land dataset."""


class ERA5AvailabilityError(RuntimeError):
    """Requested meteorological data are not yet available."""


def calculate_sha256(path):

    digest = hashlib.sha256()

    with path.open("rb") as file:

        for block in iter(
                lambda: file.read(65536),
                b""
        ):

            digest.update(block)

    return digest.hexdigest()


def iso_utc(value):

    import pandas as pd

    timestamp = pd.Timestamp(value)

    if timestamp.tzinfo is None:

        timestamp = timestamp.tz_localize("UTC")

    else:

        timestamp = timestamp.tz_convert("UTC")

    return timestamp.isoformat().replace(
        "+00:00",
        "Z"
    )


def validate_era5_dataset(
        path,
        required_start,
        required_end,
        aoi
):

    import numpy as np
    import pandas as pd
    import xarray as xr

    from insar4sm.ERA5.Download_ERA5_land import (
        get_bbox_cdsapi
    )

    path = shared_file(path)

    if path.stat().st_size <= 0:

        raise ERA5ValidationError(
            "ERA5-Land file is empty"
        )

    with xr.open_dataset(path) as dataset:

        for variable in REQUIRED_VARIABLES:

            if variable not in dataset:

                raise ERA5ValidationError(
                    f"Missing ERA5 variable: {variable}"
                )

        for coordinate in ("time", "x", "y"):

            if coordinate not in dataset.coords:

                raise ERA5ValidationError(
                    f"Missing ERA5 coordinate: {coordinate}"
                )

        if dataset["tp"].attrs.get("units") != "mm/hour":

            raise ERA5ValidationError(
                "Invalid hourly precipitation units"
            )

        times = pd.DatetimeIndex(

            pd.to_datetime(
                dataset.time.values,
                utc=True
            )
        )

        if times.empty:

            raise ERA5ValidationError(
                "ERA5 time axis is empty"
            )

        if times.hasnans:

            raise ERA5ValidationError(
                "Invalid ERA5 timestamps"
            )

        if times.has_duplicates:

            raise ERA5ValidationError(
                "Duplicate ERA5 timestamps"
            )

        if not times.is_monotonic_increasing:

            raise ERA5ValidationError(
                "ERA5 timestamps are not chronological"
            )

        start = pd.Timestamp(required_start)

        end = pd.Timestamp(required_end)

        if start.tzinfo is None:

            start = start.tz_localize("UTC")

        else:

            start = start.tz_convert("UTC")

        if end.tzinfo is None:

            end = end.tz_localize("UTC")

        else:

            end = end.tz_convert("UTC")

        required = pd.date_range(

            start=start.floor("h"),

            end=end.floor("h"),

            freq="h"
        )

        missing = required.difference(times)

        if len(missing) > 0:

            raise ERA5ValidationError(
                "Incomplete ERA5 hourly coverage"
            )

        # Use the same geographic compatibility
        # criteria as the original ERA5 class.

        lat_max, lon_min, lat_min, lon_max = (
            get_bbox_cdsapi(str(aoi))
        )

        actual_bounds = [

            float(dataset.y.max()),

            float(dataset.x.min()),

            float(dataset.y.min()),

            float(dataset.x.max())
        ]

        expected_bounds = [

            lat_max,

            lon_min,

            lat_min,

            lon_max
        ]

        if not np.allclose(

                actual_bounds,

                expected_bounds,

                atol=0.01
        ):

            raise ERA5ValidationError(
                "ERA5 geographic coverage mismatch"
            )

        # Inspect the required interval without changing
        # or interpolating any meteorological values.

        positions = times.get_indexer(required)

        for variable in REQUIRED_VARIABLES:

            values = dataset[variable]

            if "time" not in values.dims:

                raise ERA5ValidationError(
                    "Meteorological variable has no time dimension"
                )

            selected = values.isel(
                time=positions
            )

            if selected.size == 0:

                raise ERA5ValidationError(
                    "Meteorological variable is empty"
                )

            if not np.isfinite(selected).any().item():

                raise ERA5ValidationError(
                    f"No valid values for {variable}"
                )

        metadata = {

            "available_start":
                iso_utc(times[0]),

            "available_end":
                iso_utc(times[-1]),

            "validatedCoverageStart":
                iso_utc(required[0]),

            "validatedCoverageEnd":
                iso_utc(required[-1]),

            "availableHourCount":
                int(len(times)),

            "requiredHourCount":
                int(len(required)),

            "missingHourCount":
                0,

            "hourlyCoverageComplete":
                True,

            "variables":
                list(REQUIRED_VARIABLES),

            "precipitationUnit":
                "mm/hour",

            "bounds": {

                "west":
                    actual_bounds[1],

                "south":
                    actual_bounds[2],

                "east":
                    actual_bounds[3],

                "north":
                    actual_bounds[0]
            }
        }

    return metadata


def hourly_coverage_truncated(requested_end, effective_end):
    """Report only missing required hourly observations, not sub-hour rounding."""
    import pandas as pd

    return pd.Timestamp(effective_end).floor("h") < pd.Timestamp(requested_end).floor("h")


def build_result(
        path,
        aoi_code,
        metadata,
        reused,
        requested_start,
        requested_end,
        effective_end
):

    path = shared_file(path)

    size_bytes = path.stat().st_size

    checksum = calculate_sha256(path)

    if path.stat().st_size != size_bytes:

        raise ERA5ValidationError(
            "ERA5 file changed during validation"
        )

    return {

        "path":
            str(path),

        "relativePath":
            path.relative_to(
                ROOT.resolve()
            ).as_posix(),

        "aoiCode":
            aoi_code,

        "datasetType":
            "ERA5_LAND",

        "source":
            ERA5_SOURCE,

        "product":
            ERA5_PRODUCT,

        "sizeBytes":
            size_bytes,

        "sha256":
            checksum,

        "validatedAt":
            utc_now(),

        "reused":
            reused,

        "requested_start":
            iso_utc(requested_start),

        "requested_end":
            iso_utc(requested_end),

        "effective_end":
            iso_utc(effective_end),

        "coverage_truncated":
            hourly_coverage_truncated(requested_end, effective_end),

        "precipitationHistoryDays":
            PRECIPITATION_HISTORY_DAYS,

        **metadata
    }


def era5(args, aoi):

    from insar4sm.ERA5.ERA5_class import ERA5

    aoi_code = validate_aoi_code(
        args.aoi
    )

    aoi = shared_file(aoi)

    validate_period(
        args.start,
        args.end
    )

    sar_start = parse_datetime(
        args.start
    )

    meteorological_start = (

            sar_start

            - timedelta(
        days=PRECIPITATION_HISTORY_DAYS
    )
    )

    directory = shared_directory(

        ROOT / "era5" / aoi_code,

        create=True
    )

    event(

        "era5",

        "RUNNING",

        aoiCode=aoi_code,

        phase="INITIALIZATION",

        requestedStart=args.start,

        requestedEnd=args.end,

        precipitationHistoryDays=(
            PRECIPITATION_HISTORY_DAYS
        )
    )

    # Preserve the original scientific ERA5 workflow.

    worker = ERA5({

        "projectfolder":
            str(directory),

        "time_start":
            meteorological_start.strftime(FORMAT),

        "time_end":
            args.end,

        "AOI_File":
            str(aoi),

        "ERA5_variables":
            list(ERA5_VARIABLES)
    })

    requested_start = (
        worker.request_start_datetime
    )

    requested_end = (
        worker.request_end_datetime
    )

    effective_end = (
        worker.ERA5_last_datetime
    )

    if effective_end <= requested_start:

        raise ERA5AvailabilityError(
            "Requested period is outside available ERA5 range"
        )

    if effective_end < requested_end:

        event(

            "era5",

            "WARNING",

            aoiCode=aoi_code,

            warningCode="ERA5_AVAILABILITY_LIMIT",

            requestedEnd=iso_utc(requested_end),

            availableEnd=iso_utc(effective_end)
        )

    event(

        "era5",

        "RUNNING",

        aoiCode=aoi_code,

        phase="CHECK_EXISTING_DATASETS"
    )

    # Original ERA5 cache and missing-period detection.

    worker.get_download_dates()

    reused = not bool(
        worker.time_spans
    )

    if reused:

        event(

            "era5",

            "REUSED",

            aoiCode=aoi_code,

            dataset="ERA5_LAND"
        )

    else:

        event(

            "era5",

            "RUNNING",

            aoiCode=aoi_code,

            phase="DOWNLOAD",

            missingIntervalCount=len(
                worker.time_spans
            )
        )

    # Original download, preprocessing and merging.

    worker.download_ERA5_data()

    event(

        "era5",

        "RUNNING",

        aoiCode=aoi_code,

        phase="VALIDATION"
    )

    output = shared_file(
        worker.era5_merged_filename
    )

    metadata = validate_era5_dataset(

        output,

        requested_start,

        effective_end,

        aoi
    )

    event(

        "era5",

        "RUNNING",

        aoiCode=aoi_code,

        phase="CREATE_ERA5_POLYGONS"
    )

    # Original geographic preprocessing.

    worker.create_ERA5_polygons()

    return build_result(

        output,

        aoi_code,

        metadata,

        reused,

        requested_start,

        requested_end,

        effective_end
    )

# ============================================================================
# BEGIN ADDITIONS: NISAR coverage-based batch execution (Java integration)
# ============================================================================


def _era5_batch_path(args):
    """Resolve the temporary meteorological dataset owned by the active batch."""
    import re
    from ..configuration import shared_path

    batch_id = args.batch_id
    if not isinstance(batch_id, str) or not re.fullmatch(
            r"[A-Za-z0-9][A-Za-z0-9_-]{0,95}", batch_id):
        raise ValueError("Invalid batch identifier")
    return shared_path(ROOT / "era5" / "batches" / batch_id
                       / "ERA5" / "merged_ERA5.nc")


def _era5_batch_period(args):
    """Preserve the original precipitation history and ERA5 availability rule."""
    import pandas as pd

    validate_period(args.start, args.end)
    start = (pd.Timestamp(parse_datetime(args.start))
             - pd.Timedelta(days=PRECIPITATION_HISTORY_DAYS)).floor("h")
    end = pd.Timestamp(parse_datetime(args.end))
    # Java already limits end to the last required NISAR acquisition day.
    # ERA5 offers hourly samples, so a day ending at 23:59:59 requires
    # coverage through 23:00, not an additional download after 23:00.
    # Preserve the original six-day availability allowance.
    effective = min(end.floor("h"),
                    (pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=6)).floor("D"))
    if effective <= start:
        raise ERA5AvailabilityError("Requested period is outside available ERA5 range")
    return start, end, effective


def validate_complete_era5_batch(path, required_start, required_end, aoi):
    """Validate the required 0.1-degree cells and hours in a larger local file.

    Validate spatial and temporal coverage.
    Leave meteorological value handling to the original InSAR4SM.
    """
    import numpy as np
    import pandas as pd
    import xarray as xr
    import geopandas as gpd
    from insar4sm.ERA5.Download_ERA5_land import get_bbox_cdsapi

    path = shared_file(path)
    aoi = shared_file(aoi)
    geometry = gpd.read_file(aoi)
    if (len(geometry) != 1 or geometry.crs is None
            or geometry.crs.to_epsg() != 4326
            or geometry.geometry.is_empty.any() or not geometry.geometry.is_valid.all()):
        raise ValueError("Expected a single valid EPSG:4326 AOI polygon")
    north, west, south, east = get_bbox_cdsapi(str(aoi))
    # Integer tenths avoid floating-point accumulation on the native grid.
    expected_x = np.arange(round(west * 10), round(east * 10) + 1) / 10
    expected_y = np.arange(round(south * 10), round(north * 10) + 1) / 10
    required = pd.date_range(pd.Timestamp(required_start).floor("h"),
                             pd.Timestamp(required_end).floor("h"), freq="h")
    if required.empty:
        raise ERA5ValidationError("Empty required time range")

    with xr.open_dataset(path) as dataset:
        for axis in ("x", "y", "time"):
            if axis not in dataset.coords or dataset[axis].dims != (axis,):
                raise ERA5ValidationError(f"Invalid ERA5 coordinate: {axis}")
        for variable in REQUIRED_VARIABLES:
            if variable not in dataset or set(dataset[variable].dims) != {"time", "x", "y"}:
                raise ERA5ValidationError(f"Missing or invalid ERA5 variable: {variable}")
        if dataset.tp.attrs.get("units") != "mm/hour":
            raise ERA5ValidationError("Invalid hourly precipitation units")
        times = pd.DatetimeIndex(pd.to_datetime(dataset.time.values, utc=True))
        if times.empty or times.hasnans or times.has_duplicates or not times.is_monotonic_increasing:
            raise ERA5ValidationError("Invalid ERA5 time axis")
        positions = times.get_indexer(required)
        if (positions < 0).any():
            raise ERA5ValidationError("Incomplete ERA5 hourly coverage")

        def indices(axis, expected):
            values = np.asarray(dataset[axis].values, dtype=float)
            if not len(values) or not np.isfinite(values).all():
                raise ERA5ValidationError("Invalid ERA5 spatial coordinates")
            diffs = np.diff(values)
            if not (np.all(diffs > 0) or np.all(diffs < 0)):
                raise ERA5ValidationError("Non-monotonic ERA5 spatial coordinates")
            if not np.allclose(abs(diffs), 0.1, atol=1e-5, rtol=0):
                raise ERA5ValidationError("Unexpected ERA5 grid spacing")
            result = [int(np.argmin(abs(values - coordinate))) for coordinate in expected]
            if not np.allclose(values[result], expected, atol=1e-5, rtol=0):
                raise ERA5ValidationError("Incomplete ERA5 geographic coverage")
            return result

        indices("x", expected_x)
        indices("y", expected_y)
        return {
            "available_start": iso_utc(times[0]),
            "available_end": iso_utc(times[-1]),
            "validatedCoverageStart": iso_utc(required[0]),
            "validatedCoverageEnd": iso_utc(required[-1]),
            "availableHourCount": int(len(times)),
            "requiredHourCount": int(len(required)),
            "missingHourCount": 0,
            "hourlyCoverageComplete": True,
            "fullyCovered": True,
            "variables": list(REQUIRED_VARIABLES),
            "precipitationUnit": "mm/hour",
            "bounds": {"west": float(dataset.x.min()), "east": float(dataset.x.max()),
                       "south": float(dataset.y.min()), "north": float(dataset.y.max())},
        }


def acquire_era5_batch(args, aoi):
    """Online command: acquire ERA5 for the Java-selected batch geometry."""
    import pandas as pd
    from insar4sm.ERA5.ERA5_class import ERA5

    code = validate_aoi_code(args.aoi)
    start, end, effective = _era5_batch_period(args)
    batch_aoi = shared_file(args.batch_aoi_file)
    output = _era5_batch_path(args)
    directory = shared_directory(output.parent.parent, create=True)
    if batch_aoi == output:
        raise ValueError("Batch geometry must not be the ERA5 output")

    # Use the original worker and its availability rule. Normalize only
    # the integration's requested hourly boundary, not scientific values.
    worker = ERA5({"projectfolder": str(directory),
                   "time_start": start.strftime(FORMAT),
                   "time_end": end.floor("h").strftime(FORMAT),
                   "AOI_File": str(batch_aoi),
                   "ERA5_variables": list(ERA5_VARIABLES)})
    effective = pd.Timestamp(worker.ERA5_last_datetime)
    effective = effective.tz_localize("UTC") if effective.tzinfo is None else effective.tz_convert("UTC")
    if effective <= start:
        raise ERA5AvailabilityError("Requested period is outside available ERA5 range")

    event("era5", "RUNNING", aoiCode=code, batchId=args.batch_id,
          phase="ACQUIRE_BATCH_ERA5")

    # Validate the entire required interval, not merely the cached file's
    # first and last time coordinate. An intact cache needs no download.
    if output.is_file():
        try:
            metadata = validate_complete_era5_batch(output, start, effective, batch_aoi)
        except (ValueError, OSError):
            metadata = None
        if metadata is not None:
            validate_complete_era5_batch(output, start, effective, aoi)
            result = build_result(output, code, metadata, True, start, end, effective)
            event("era5", "REUSED", aoiCode=code, batchId=args.batch_id,
                  sizeBytes=result["sizeBytes"])
            return {**result, "batchId": args.batch_id, "localOnly": True}

    # Let the original worker extend compatible cached time spans.
    # If the existing merged file is unreadable, or has internal missing
    # hours despite covering both endpoints, rebuild it atomically through
    # the same scientific worker instead of repeatedly accepting it.
    try:
        worker.get_download_dates()
    except (OSError, ValueError, KeyError):
        worker.merged_is_valid = False
        worker.time_spans = [(worker.request_start_datetime, worker.ERA5_last_datetime)]
    if not worker.time_spans:
        worker.merged_is_valid = False
        worker.time_spans = [(worker.request_start_datetime, worker.ERA5_last_datetime)]

    worker.download_ERA5_data()
    metadata = validate_complete_era5_batch(output, start, effective, batch_aoi)
    validate_complete_era5_batch(output, start, effective, aoi)
    result = build_result(output, code, metadata, False, start, end, effective)
    return {**result, "batchId": args.batch_id, "localOnly": False}


def assess_era5_batch_coverage(args, aoi):
    """Offline command: report whether local meteorology covers this AOI."""
    code = validate_aoi_code(args.aoi)
    start, end, effective = _era5_batch_period(args)
    path = _era5_batch_path(args)
    if not path.is_file():
        return {"aoiCode": code, "batchId": args.batch_id,
                "fullyCovered": False, "reason": "ERA5_NOT_AVAILABLE"}
    try:
        metadata = validate_complete_era5_batch(path, start, effective, aoi)
    except (ERA5ValidationError, OSError):
        return {"aoiCode": code, "batchId": args.batch_id,
                "fullyCovered": False, "reason": "ERA5_INCOMPLETE_OR_INVALID"}
    return {**metadata, "aoiCode": code, "batchId": args.batch_id,
            "path": str(path), "coverage_truncated": hourly_coverage_truncated(end, effective),
            "effective_end": iso_utc(effective)}


def era5_from_existing_batch_data(args, aoi):
    """Offline command: return the validated shared NetCDF descriptor.

    The original convert_to_df selects the AOI's intersecting cells itself.
    No copy, download fallback or network access is required here.
    """
    code = validate_aoi_code(args.aoi)
    start, end, effective = _era5_batch_period(args)
    path = shared_file(_era5_batch_path(args))
    metadata = validate_complete_era5_batch(path, start, effective, aoi)
    result = build_result(path, code, metadata, True, start, end, effective)
    event("era5", "REUSED", aoiCode=code, batchId=args.batch_id,
          sizeBytes=result["sizeBytes"])
    return {**result, "batchId": args.batch_id, "localOnly": True}


# ============================================================================
# END ADDITIONS: NISAR coverage-based batch execution (Java integration)
# ============================================================================
