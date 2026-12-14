"""DEM acquisition and validation for Java Service Integration."""

import hashlib
import uuid

import numpy as np
import geopandas as gpd
import rasterio

from rasterio.mask import mask
from rasterio.warp import transform_bounds
from rasterio.errors import RasterioError

from ..configuration import (
    ROOT,
    validate_aoi_code,
    shared_file,
    shared_path,
    shared_directory
)

from ..progress import event, utc_now


DEM_SOURCE = "Copernicus GLO-30"

DEM_PRODUCT = "glo_30"

DEM_MARGIN_DEGREES = 0.1


class DEMValidationError(ValueError):
    """Invalid or incomplete DEM dataset."""


def calculate_sha256(path):

    digest = hashlib.sha256()

    with path.open("rb") as file:

        for block in iter(
                lambda: file.read(65536),
                b""
        ):

            digest.update(block)

    return digest.hexdigest()


def read_aoi(aoi):

    aoi = shared_file(aoi)

    geometry = gpd.read_file(aoi)

    if geometry.empty:

        raise ValueError("AOI contains no geometry")

    if geometry.crs is None:

        raise ValueError("AOI CRS is missing")

    if (
            geometry.geometry.isna().any()
            or geometry.geometry.is_empty.any()
    ):

        raise ValueError("AOI contains empty geometry")

    if not geometry.geometry.is_valid.all():

        raise ValueError("AOI contains invalid geometry")

    if not geometry.geometry.geom_type.isin(
            ["Polygon", "MultiPolygon"]
    ).all():

        raise ValueError("AOI must contain polygon geometry")

    geometry = geometry.to_crs("EPSG:4326")

    bounds = geometry.total_bounds

    if not np.isfinite(bounds).all():

        raise ValueError("Invalid AOI bounds")

    if bounds[0] >= bounds[2] or bounds[1] >= bounds[3]:

        raise ValueError("Invalid AOI extent")

    return geometry


def validate_dem(path, geometry):

    path = shared_file(path)

    if path.stat().st_size <= 0:

        raise DEMValidationError("DEM file is empty")

    bounds = geometry.total_bounds

    with rasterio.open(path) as dataset:

        if dataset.driver != "GTiff":

            raise DEMValidationError(
                "DEM must be a GeoTIFF"
            )

        if dataset.crs is None:

            raise DEMValidationError(
                "DEM CRS is missing"
            )

        if dataset.count != 1:

            raise DEMValidationError(
                "DEM must contain one raster band"
            )

        if dataset.width <= 0 or dataset.height <= 0:

            raise DEMValidationError(
                "Invalid DEM raster dimensions"
            )

        if dataset.transform.is_degenerate:

            raise DEMValidationError(
                "Invalid DEM spatial transformation"
            )

        west, south, east, north = transform_bounds(

            dataset.crs,

            "EPSG:4326",

            *dataset.bounds,

            densify_pts=21
        )

        if not np.isfinite(
                [west, south, east, north]
        ).all():

            raise DEMValidationError(
                "Invalid DEM bounds"
            )

        if not (
                west <= bounds[0]
                and south <= bounds[1]
                and east >= bounds[2]
                and north >= bounds[3]
        ):

            raise DEMValidationError(
                "DEM does not cover the AOI extent"
            )

        projected_geometry = geometry.to_crs(
            dataset.crs
        )

        shapes = list(
            projected_geometry.geometry
        )

        elevations, _ = mask(

            dataset,

            shapes,

            crop=True,

            filled=False,

            indexes=1
        )

        values = elevations.compressed()

        finite_values = values[
            np.isfinite(values)
        ]

        if finite_values.size == 0:

            raise DEMValidationError(
                "DEM contains no valid elevations inside AOI"
            )

        if finite_values.size != values.size:

            raise DEMValidationError(
                "DEM contains non-finite elevations inside AOI"
            )

        metadata = {

            "coordinateReferenceSystem":
                dataset.crs.to_string(),

            "width":
                int(dataset.width),

            "height":
                int(dataset.height),

            "bandCount":
                int(dataset.count),

            "dataType":
                dataset.dtypes[0],

            "bounds": {

                "west": float(west),

                "south": float(south),

                "east": float(east),

                "north": float(north)
            },

            "validElevationCount":
                int(finite_values.size),

            "minimumElevation":
                float(np.min(finite_values)),

            "maximumElevation":
                float(np.max(finite_values)),

            "meanElevation":
                float(np.mean(
                    finite_values,
                    dtype=np.float64
                ))
        }

    return metadata


def build_result(
        path,
        aoi_code,
        metadata,
        reused,
        acquired_now
):

    path = shared_file(path)

    size_bytes = path.stat().st_size

    checksum = calculate_sha256(path)

    if path.stat().st_size != size_bytes:

        raise DEMValidationError(
            "DEM changed during validation"
        )

    result = {

        "path":
            str(path),

        "relativePath":
            path.relative_to(
                ROOT.resolve()
            ).as_posix(),

        "aoiCode":
            aoi_code,

        "datasetType":
            "DEM",

        "reused":
            reused,

        "sizeBytes":
            size_bytes,

        "sha256":
            checksum,

        "validatedAt":
            utc_now(),

        "measurementUnit":
            "m",

        **metadata
    }

    if acquired_now:

        result.update({

            "source":
                DEM_SOURCE,

            "product":
                DEM_PRODUCT,

            "verticalReference":
                "ELLIPSOIDAL",

            "marginDegrees":
                DEM_MARGIN_DEGREES
        })

    return result


def dem(args, aoi):

    from insar4sm.geocoded_stack import get_dem

    aoi_code = validate_aoi_code(
        args.aoi
    )

    geometry = read_aoi(aoi)

    directory = shared_directory(

        ROOT / "dem" / aoi_code,

        create=True
    )

    output = shared_path(
        directory / "dem.tif"
    )

    event(

        "dem",

        "RUNNING",

        aoiCode=aoi_code,

        phase="CHECK_EXISTING_DATASET"
    )

    # Reuse an existing DEM only after validation.

    if output.exists():

        if not output.is_file():

            raise DEMValidationError(
                "DEM output path is not a regular file"
            )

        try:

            metadata = validate_dem(
                output,
                geometry
            )

        except (
                DEMValidationError,
                RasterioError
        ):

            event(

                "dem",

                "WARNING",

                aoiCode=aoi_code,

                warningCode="INVALID_EXISTING_DEM"
            )

        else:

            result = build_result(

                output,

                aoi_code,

                metadata,

                reused=True,

                acquired_now=False
            )

            event(

                "dem",

                "REUSED",

                aoiCode=aoi_code,

                dataset="DEM",

                sizeBytes=result["sizeBytes"]
            )

            return result

    # Download to a temporary file.
    # Preserve the existing dataset until validation succeeds.

    temporary = shared_path(

        directory
        / f"dem-{uuid.uuid4().hex}.tmp.tif"
    )

    try:

        event(

            "dem",

            "RUNNING",

            aoiCode=aoi_code,

            phase="DOWNLOAD",

            dataset="DEM",

            source=DEM_SOURCE
        )

        get_dem(

            str(aoi),

            str(temporary)
        )

        event(

            "dem",

            "RUNNING",

            aoiCode=aoi_code,

            phase="VALIDATION"
        )

        metadata = validate_dem(

            temporary,

            geometry
        )

        result = build_result(

            temporary,

            aoi_code,

            metadata,

            reused=False,

            acquired_now=True
        )

        # Atomic replacement after successful validation.

        temporary.replace(output)

        result["path"] = str(output)

        result["relativePath"] = output.relative_to(
            ROOT.resolve()
        ).as_posix()

        return result

    finally:

        temporary.unlink(
            missing_ok=True
        )

# ============================================================================
# BEGIN ADDITIONS: NISAR coverage-based batch execution (Java integration)
# ============================================================================


def _dem_batch_path(args):
    """Resolve the DEM owned by the active batch, never an unrelated AOI."""
    import re

    batch_id = args.batch_id
    if not isinstance(batch_id, str) or not re.fullmatch(
            r"[A-Za-z0-9][A-Za-z0-9_-]{0,95}", batch_id):
        raise ValueError("Invalid batch identifier")
    return shared_path(ROOT / "dem" / "batches" / batch_id / "dem.tif")


def _dem_required_geometry(aoi, margin_m):
    """Conservative rectangular processing extent plus interpolation support.

    Use a local metric CRS rather than interpreting metres as degrees.
    The extra 100 m is a conservative GLO-30 interpolation allowance.
    Exact SAR-grid coverage is checked separately when building stacks.
    """
    from shapely.geometry import box

    if type(margin_m) is not int or margin_m < 125:
        raise ValueError("DEM margin must be at least 125 metres")
    geometry = read_aoi(aoi)
    crs = geometry.estimate_utm_crs()
    metric = geometry.to_crs(crs)
    west, south, east, north = metric.total_bounds
    pad = margin_m + 100
    return gpd.GeoDataFrame(geometry=[box(west - pad, south - pad,
                                          east + pad, north + pad)],
                            crs=crs).to_crs("EPSG:4326")


def validate_complete_dem(path, geometry):
    """Require every DEM pixel touching the required extent to be valid.

    The original validator remains unchanged. This stricter check is used
    only by the new batch commands. It never downloads or repairs data.
    """
    from rasterio.features import geometry_mask, geometry_window
    from rasterio.errors import WindowError

    metadata = validate_dem(path, geometry)
    with rasterio.open(shared_file(path)) as dataset:
        shapes = list(geometry.to_crs(dataset.crs).geometry)
        try:
            window = geometry_window(dataset, shapes, boundless=True)
        except WindowError as exc:
            raise DEMValidationError("DEM does not cover required extent") from exc
        if (window.col_off < 0 or window.row_off < 0
                or window.col_off + window.width > dataset.width
                or window.row_off + window.height > dataset.height):
            raise DEMValidationError("DEM does not cover required raster window")
        data = dataset.read(1, window=window, masked=True)
        required = geometry_mask(shapes, out_shape=data.shape,
                                 transform=dataset.window_transform(window),
                                 invert=True, all_touched=True)
        count = int(required.sum())
        if count == 0:
            raise DEMValidationError("No DEM pixels in required extent")
        valid = (~np.ma.getmaskarray(data)) & np.isfinite(data.data)
        if not valid[required].all():
            raise DEMValidationError("DEM has missing elevations in required extent")
    return {**metadata, "requiredPixelCount": count,
            "validRequiredPixelCount": count, "fullyCovered": True}


def acquire_dem_batch(args, aoi):
    """Online command: acquire one DEM for the Java-selected batch geometry.

    Reuse an existing valid batch file, otherwise use original get_dem().
    Java owns the workspace lifetime and supplies a unique batch identifier.
    """
    from insar4sm.geocoded_stack import get_dem

    code = validate_aoi_code(args.aoi)
    seed = _dem_required_geometry(aoi, args.margin_m)
    batch_aoi = shared_file(args.batch_aoi_file)
    required = _dem_required_geometry(batch_aoi, args.margin_m)
    output = _dem_batch_path(args)
    shared_directory(output.parent, create=True)
    if output.is_file():
        try:
            metadata = validate_complete_dem(output, required)
            validate_complete_dem(output, seed)
        except (DEMValidationError, RasterioError):
            pass
        else:
            result = build_result(output, code, metadata, True, False)
            event("dem", "REUSED", aoiCode=code, batchId=args.batch_id)
            return {**result, "batchId": args.batch_id, "localOnly": True}
    temporary = shared_path(output.parent / f"dem-{uuid.uuid4().hex}.tmp.tif")
    try:
        event("dem", "RUNNING", aoiCode=code, batchId=args.batch_id,
              phase="DOWNLOAD_BATCH_DEM")
        # Allow larger processing margins than the original default when needed.
        from tempfile import TemporaryDirectory
        with TemporaryDirectory(dir=output.parent) as directory:
            extent = shared_path(output.parent / directory / "extent.geojson")
            required.to_file(extent, driver="GeoJSON", index=False)
            get_dem(str(extent), str(temporary))
        metadata = validate_complete_dem(temporary, required)
        validate_complete_dem(temporary, seed)
        result = build_result(temporary, code, metadata, False, True)
        temporary.replace(output)
        result.update(path=str(output), relativePath=output.relative_to(ROOT.resolve()).as_posix(),
                      batchId=args.batch_id, localOnly=False)
        return result
    finally:
        temporary.unlink(missing_ok=True)


def assess_dem_batch_coverage(args, aoi):
    """Offline command: report whether the active batch DEM covers an AOI."""
    code = validate_aoi_code(args.aoi)
    path = _dem_batch_path(args)
    required = _dem_required_geometry(aoi, args.margin_m)
    if not path.is_file():
        return {"aoiCode": code, "batchId": args.batch_id,
                "fullyCovered": False, "reason": "DEM_NOT_AVAILABLE"}
    try:
        metadata = validate_complete_dem(path, required)
    except (DEMValidationError, RasterioError):
        return {"aoiCode": code, "batchId": args.batch_id,
                "fullyCovered": False, "reason": "DEM_INCOMPLETE_OR_INVALID"}
    return {"aoiCode": code, "batchId": args.batch_id, "fullyCovered": True,
            "path": str(path), "bounds": metadata["bounds"]}


def dem_from_existing_batch_data(args, aoi):
    """Offline command: return a validated descriptor of the same batch DEM.

    No copying, network access or download fallback. Java passes the returned
    path explicitly to SAR preparation and the processing manifest.
    """
    code = validate_aoi_code(args.aoi)
    path = shared_file(_dem_batch_path(args))
    metadata = validate_complete_dem(path, _dem_required_geometry(aoi, args.margin_m))
    result = build_result(path, code, metadata, True, False)
    event("dem", "REUSED", aoiCode=code, batchId=args.batch_id,
          sizeBytes=result["sizeBytes"])
    return {**result, "batchId": args.batch_id, "localOnly": True}


# ============================================================================
# END ADDITIONS: NISAR coverage-based batch execution (Java integration)
# ============================================================================
