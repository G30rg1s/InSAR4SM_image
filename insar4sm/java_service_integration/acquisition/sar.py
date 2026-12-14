"""SAR acquisition for Java Service Integration."""

import hashlib

from ..configuration import (
    ROOT,
    PROCESSING_GRID_SIZE_METERS,
    validate_aoi_code,
    validate_sensor,
    validate_period,
    parse_datetime,
    shared_file,
    shared_directory
)

from ..progress import event, utc_now


class SARValidationError(ValueError):
    """Invalid or incompatible SAR stack."""


def calculate_sha256(path):

    digest = hashlib.sha256()

    with path.open("rb") as file:

        for block in iter(
                lambda: file.read(65536),
                b""
        ):

            digest.update(block)

    return digest.hexdigest()


def validate_stack(
        path,
        sensor,
        start,
        end,
        min_acquisitions
):

    import numpy as np
    import pandas as pd

    from rasterio.crs import CRS

    path = shared_file(path)

    if path.suffix.lower() != ".npz":

        raise SARValidationError(
            "Expected NPZ SAR stack"
        )

    if path.stat().st_size <= 0:

        raise SARValidationError(
            "SAR stack is empty"
        )

    required_fields = {

        "slc",

        "datetimes",

        "x",

        "y",

        "epsg",

        "incLocal",

        "hgt",

        "freq_GHz",

        "sensor",

        "track"
    }

    with np.load(
            path,
            allow_pickle=False
    ) as stack:

        missing = required_fields.difference(
            stack.files
        )

        if missing:

            raise SARValidationError(
                "Missing required SAR stack fields"
            )

        actual_sensor = str(
            stack["sensor"].item()
        )

        if actual_sensor != sensor:

            raise SARValidationError(
                "SAR sensor mismatch"
            )

        track_id = str(
            stack["track"].item()
        )

        if not track_id.strip():

            raise SARValidationError(
                "Missing SAR track ID"
            )

        dates = pd.DatetimeIndex(

            pd.to_datetime(
                stack["datetimes"],
                utc=True,
                errors="raise"
            )
        )

        if dates.empty or dates.hasnans:

            raise SARValidationError(
                "Invalid SAR acquisition timestamps"
            )

        if dates.has_duplicates:

            raise SARValidationError(
                "Duplicate SAR acquisitions"
            )

        if not dates.is_monotonic_increasing:

            raise SARValidationError(
                "SAR acquisitions are not chronological"
            )

        if len(dates) < min_acquisitions:

            raise SARValidationError(
                "Insufficient total SAR acquisitions"
            )

        if dates[0] < pd.Timestamp(start):

            raise SARValidationError(
                "SAR acquisition before requested period"
            )

        if dates[-1] > pd.Timestamp(end):

            raise SARValidationError(
                "SAR acquisition after requested period"
            )

        x = stack["x"]

        y = stack["y"]

        if x.ndim != 1 or y.ndim != 1:

            raise SARValidationError(
                "Invalid SAR coordinate dimensions"
            )

        if len(x) < 2 or len(y) < 2:

            raise SARValidationError(
                "Invalid SAR grid size"
            )

        if not (
                np.isfinite(x).all()
                and np.isfinite(y).all()
        ):

            raise SARValidationError(
                "Invalid SAR grid coordinates"
            )

        for axis in (x, y):

            differences = np.diff(axis)

            if not (
                    np.all(differences > 0)
                    or np.all(differences < 0)
            ):

                raise SARValidationError(
                    "SAR coordinates are not strictly monotonic"
                )

        expected_shape = (
            len(y),
            len(x)
        )

        slc = stack["slc"]

        if slc.shape != (
                len(dates),
                *expected_shape
        ):

            raise SARValidationError(
                "SAR stack dimensions mismatch"
            )

        if not np.iscomplexobj(slc):

            raise SARValidationError(
                "Expected complex SAR observations"
            )

        for index in range(len(dates)):

            if not np.isfinite(
                    slc[index]
            ).any():

                raise SARValidationError(
                    "SAR acquisition contains no finite observations"
                )

        del slc

        incidence = stack["incLocal"]

        elevation = stack["hgt"]

        if incidence.shape != expected_shape:

            raise SARValidationError(
                "Local incidence angle dimensions mismatch"
            )

        if elevation.shape != expected_shape:

            raise SARValidationError(
                "Elevation grid dimensions mismatch"
            )

        if not np.isfinite(incidence).any():

            raise SARValidationError(
                "Missing valid incidence angles"
            )

        if not np.isfinite(elevation).any():

            raise SARValidationError(
                "Missing valid elevation values"
            )

        epsg = int(
            stack["epsg"].item()
        )

        crs = CRS.from_epsg(epsg)

        frequency = float(
            stack["freq_GHz"].item()
        )

        if not np.isfinite(frequency) or frequency <= 0:

            raise SARValidationError(
                "Invalid radar frequency"
            )

        acquisition_dates = [

            timestamp.isoformat().replace(
                "+00:00",
                "Z"
            )

            for timestamp in dates
        ]

        metadata = {

            "trackId":
                track_id,

            "sensor":
                sensor,

            "coordinateReferenceSystem":
                crs.to_string(),

            "frequencyGHz":
                frequency,

            "width":
                int(len(x)),

            "height":
                int(len(y)),

            "sarAcquisitionDates":
                acquisition_dates,

            "totalAcquisitionCount":
                len(acquisition_dates),

            "firstAcquisition":
                acquisition_dates[0],

            "lastAcquisition":
                acquisition_dates[-1]
        }

    size_bytes = path.stat().st_size

    checksum = calculate_sha256(path)

    if path.stat().st_size != size_bytes:

        raise SARValidationError(
            "SAR stack changed during validation"
        )

    return {

        "path":
            str(path),

        "relativePath":
            path.relative_to(
                ROOT.resolve()
            ).as_posix(),

        "sizeBytes":
            size_bytes,

        "sha256":
            checksum,

        "validatedAt":
            utc_now(),

        **metadata
    }


def sar(args, aoi):

    aoi_code = validate_aoi_code(
        args.aoi
    )

    sensor = validate_sensor(
        args.sensor
    )

    aoi = shared_file(aoi)

    validate_period(
        args.start,
        args.end
    )

    start = parse_datetime(
        args.start
    )

    end = parse_datetime(
        args.end
    )

    if (
            type(args.min_acquisitions) is not int
            or args.min_acquisitions < 1
    ):

        raise ValueError(
            "Invalid total SAR acquisition minimum"
        )

    if (
            type(args.margin_m) is not int
            or args.margin_m < PROCESSING_GRID_SIZE_METERS
    ):

        raise ValueError(
            "SAR margin must be at least the processing grid size"
        )

    dem_file = shared_file(

        ROOT
        / "dem"
        / aoi_code
        / "dem.tif"
    )

    if sensor == "S1":

        from insar4sm.S1.s1_cslc import (
            build_s1_stacks as build
        )

        satellite_mission = "SENTINEL_1"

        polarization = "VV"

        dataset_type = "SENTINEL_1"

        kwargs = {

            "keep_safe": True
        }

    else:

        from insar4sm.NISAR.nisar_gslc import (
            build_nisar_stacks as build
        )

        satellite_mission = "NISAR"

        polarization = "HH"

        dataset_type = "NISAR"

        kwargs = {}

    workspace_name = (

        f"{args.start}_{args.end}"

        f"_m{args.margin_m}"

        f"_n{args.min_acquisitions}"
    )

    output = shared_directory(

        ROOT
        / "sar"
        / aoi_code
        / sensor
        / workspace_name,

        create=True
    )

    event(

        "sar",

        "RUNNING",

        aoiCode=aoi_code,

        satelliteMission=satellite_mission,

        polarization=polarization,

        phase="INITIALIZATION",

        minimumTotalAcquisitions=args.min_acquisitions,

        marginMeters=args.margin_m
    )

    event(

        "sar",

        "RUNNING",

        aoiCode=aoi_code,

        satelliteMission=satellite_mission,

        phase="SEARCH_AND_BUILD_STACKS"
    )

    # Execute the original scientific implementation.
    # Preserve its internal acquisition and caching logic.

    paths = build(

        str(aoi),

        args.start,

        args.end,

        str(output),

        str(dem_file),

        margin_m=args.margin_m,

        pol=polarization,

        min_acquisitions=args.min_acquisitions,

        **kwargs
    )

    if not isinstance(paths, list):

        raise SARValidationError(
            "Invalid SAR stack output"
        )

    event(

        "sar",

        "RUNNING",

        aoiCode=aoi_code,

        satelliteMission=satellite_mission,

        phase="VALIDATE_STACKS",

        totalUnits=len(paths),

        completedUnits=0
    )

    stacks = []

    track_ids = set()

    validated_paths = set()

    for index, path in enumerate(paths):

        path = shared_file(path)

        if not path.is_relative_to(output):

            raise SARValidationError(
                "SAR stack outside expected workspace"
            )

        if path in validated_paths:

            raise SARValidationError(
                "Duplicate SAR stack path"
            )

        metadata = validate_stack(

            path,

            sensor,

            start,

            end,

            args.min_acquisitions
        )

        track_id = metadata["trackId"]

        if track_id in track_ids:

            raise SARValidationError(
                "Duplicate SAR track"
            )

        track_ids.add(track_id)

        validated_paths.add(path)

        stacks.append(metadata)

        event(

            "sar",

            "RUNNING",

            aoiCode=aoi_code,

            satelliteMission=satellite_mission,

            trackId=track_id,

            phase="VALIDATE_STACKS",

            completedUnits=index + 1,

            totalUnits=len(paths),

            progressPercentage=round(

                100.0
                * (index + 1)
                / len(paths),

                3
            )
        )

    return {

        # Preserve existing Java response fields.

        "paths":
            [stack["path"] for stack in stacks],

        "stack_count":
            len(stacks),

        # Additional integration metadata.

        "aoiCode":
            aoi_code,

        "satelliteMission":
            satellite_mission,

        "sensor":
            sensor,

        "datasetType":
            dataset_type,

        "polarization":
            polarization,

        "workspace":
            str(output),

        "requestedStart":
            start.isoformat().replace(
                "+00:00",
                "Z"
            ),

        "requestedEnd":
            end.isoformat().replace(
                "+00:00",
                "Z"
            ),

        "minimumTotalAcquisitions":
            args.min_acquisitions,

        "marginMeters":
            args.margin_m,

        "totalSizeBytes":
            sum(
                stack["sizeBytes"]
                for stack in stacks
            ),

        "stacks":
            stacks
    }


# ============================================================================
# BEGIN ADDITIONS: NISAR coverage-based batch execution (Java integration)
# ============================================================================


def _nisar_batch_inputs(args, aoi):
    """Validate common parameters without invoking any acquisition."""
    from ..configuration import shared_path
    import re

    code = validate_aoi_code(args.aoi)
    if validate_sensor(args.sensor) != "NISAR":
        raise ValueError("Batch execution supports NISAR only")
    validate_period(args.start, args.end)
    if type(args.min_acquisitions) is not int or args.min_acquisitions < 1:
        raise ValueError("Invalid total SAR acquisition minimum")
    if type(args.margin_m) is not int or args.margin_m < PROCESSING_GRID_SIZE_METERS:
        raise ValueError("SAR margin must be at least the processing grid size")
    # Java supplies a unique batch identifier; never reuse an unrelated workspace.
    batch_id = args.batch_id
    if not isinstance(batch_id, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,95}", batch_id):
        raise ValueError("Invalid batch identifier")
    batch = shared_path(ROOT / "sar" / "batches" / batch_id)
    return code, shared_file(aoi), batch, parse_datetime(args.start), parse_datetime(args.end)


def _nisar_batch_chip_files(args, batch):
    """Accept only explicit chip paths owned by the active batch."""
    directory = shared_directory(batch / "chips")
    if not isinstance(args.chip_files, (list, tuple)) or not args.chip_files:
        raise ValueError("Explicit local GSLC chip paths are required")
    paths = [shared_file(path) for path in args.chip_files]
    if len(set(paths)) != len(paths):
        raise ValueError("Duplicate GSLC chip path")
    if any(not p.is_relative_to(directory) or p.suffix.lower() != ".npz" for p in paths):
        raise ValueError("GSLC chip outside active batch")
    return [str(p) for p in paths]


def acquire_nisar_batch(args, aoi):
    """Online operation: acquire wider GSLC windows for the seed AOI."""
    from insar4sm.NISAR.nisar_gslc import acquire_nisar_batch_windows
    code, aoi, batch, start, end = _nisar_batch_inputs(args, aoi)
    geometry = shared_file(args.batch_aoi_file)
    limit = getattr(args, "max_grid_pixels", 4_000_000)
    if type(limit) is not int or limit < 1:
        raise ValueError("Invalid batch pixel limit")
    output = shared_directory(batch / "chips", create=True)
    event("sar", "RUNNING", aoiCode=code, satelliteMission="NISAR",
          phase="ACQUIRE_BATCH_WINDOWS", batchId=args.batch_id)
    paths = acquire_nisar_batch_windows(
        str(aoi), args.start, args.end, str(geometry), str(output),
        args.margin_m, pol="HH", min_acquisitions=args.min_acquisitions,
        max_grid_pixels=limit)
    import numpy as np
    chips = []
    for path in paths:
        path = shared_file(path)
        if not path.is_relative_to(output):
            raise SARValidationError("GSLC chip outside batch workspace")
        with np.load(path, allow_pickle=False) as data:
            x, y = data["x"], data["y"]
            chips.append({"path": str(path),
                          "relativePath": path.relative_to(ROOT.resolve()).as_posix(),
                          "nativeId": str(data["native_id"]),
                          "trackId": str(data["track"]), "frame": str(data["frame"]),
                          "acquisitionDate": str(data["datetime"]),
                          "polarization": str(data["polarization"]),
                          "epsg": int(data["epsg"]),
                          "pixelCentreBounds": [float(x.min()), float(y.min()), float(x.max()), float(y.max())],
                          "sizeBytes": path.stat().st_size, "sha256": calculate_sha256(path)})
    return {"batchId": args.batch_id, "aoiCode": code, "sensor": "NISAR",
            "chipFiles": [c["path"] for c in chips], "chips": chips,
            "requestedStart": start.isoformat(), "requestedEnd": end.isoformat(),
            "chipCount": len(chips)}


def assess_nisar_batch_coverage(args, aoi):
    """Offline operation: actual SAR coverage, not just bounding-box overlap."""
    from insar4sm.NISAR.nisar_gslc import assess_local_nisar_coverage
    code, aoi, batch, _, _ = _nisar_batch_inputs(args, aoi)
    paths = _nisar_batch_chip_files(args, batch)
    tracks = assess_local_nisar_coverage(str(aoi), paths, args.start, args.end,
                                         args.margin_m, pol="HH",
                                         min_acquisitions=args.min_acquisitions)
    return {"batchId": args.batch_id, "aoiCode": code, "sensor": "NISAR",
            "tracks": tracks, "fullyCovered": any(t["fullyCovered"] for t in tracks),
            "coverageScope": "SAR_ONLY"}


def sar_from_existing_nisar_data(args, aoi):
    """Offline operation: build validated AOI stacks from local chips and DEM.

    No download fallback. ERA5 and dry acquisitions are validated separately.
    Preserve the existing SAR response contract for Java.
    """
    from insar4sm.NISAR.nisar_gslc import build_nisar_stacks_from_existing_data
    code, aoi, batch, start, end = _nisar_batch_inputs(args, aoi)
    paths = _nisar_batch_chip_files(args, batch)
    dem = shared_file(args.dem_file)
    # Keep stacks under the established per-AOI SAR tree for manifest validation.
    output = shared_directory(ROOT / "sar" / code / "NISAR" /
                              f"{args.start}_{args.end}_m{args.margin_m}_n{args.min_acquisitions}_batch_{args.batch_id}",
                              create=True)
    event("sar", "RUNNING", aoiCode=code, satelliteMission="NISAR",
          phase="BUILD_LOCAL_STACKS", batchId=args.batch_id)
    built = build_nisar_stacks_from_existing_data(
        str(aoi), args.start, args.end, str(output), str(dem), args.margin_m,
        paths, pol="HH", min_acquisitions=args.min_acquisitions)
    stacks = []
    seen = set()
    for path in built:
        path = shared_file(path)
        if not path.is_relative_to(output):
            raise SARValidationError("SAR stack outside expected workspace")
        metadata = validate_stack(path, "NISAR", start, end, args.min_acquisitions)
        if metadata["trackId"] in seen:
            raise SARValidationError("Duplicate SAR track")
        seen.add(metadata["trackId"])
        stacks.append(metadata)
    return {"paths": [s["path"] for s in stacks], "stack_count": len(stacks),
            "aoiCode": code, "satelliteMission": "NISAR", "sensor": "NISAR",
            "datasetType": "NISAR", "polarization": "HH", "workspace": str(output),
            "requestedStart": start.isoformat().replace("+00:00", "Z"),
            "requestedEnd": end.isoformat().replace("+00:00", "Z"),
            "minimumTotalAcquisitions": args.min_acquisitions, "marginMeters": args.margin_m,
            "totalSizeBytes": sum(s["sizeBytes"] for s in stacks), "stacks": stacks,
            "batchId": args.batch_id, "localOnly": True}


# ============================================================================
# END ADDITIONS: NISAR coverage-based batch execution (Java integration)
# ============================================================================
