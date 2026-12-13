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
            effective_end < requested_end,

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