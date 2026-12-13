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