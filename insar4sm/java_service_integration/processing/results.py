"""Scientific result statistics and export for Java Service Integration."""

import json
import os
import uuid


from ..configuration import (
    ROOT,
    shared_path,
    shared_directory,
    validate_component,
    validate_aoi_code
)

from ..acquisition.dry_acquisitions import (
    dates,
    acquisition_timestamps
)

from ..acquisition.inventory import describe_file

from ..progress import event, utc_now


RESULT_MANIFEST_VERSION = 1

SAMPLE_KIND = "GRID_POINT"


class ResultValidationError(ValueError):
    """Invalid scientific result or result metadata."""


def statistics(values):

    import numpy as np

    array = np.asarray(
        values,
        dtype=np.float64
    ).reshape(-1)

    if array.size == 0:

        raise ResultValidationError(
            "Empty AOI grid"
        )

    valid = array[
        np.isfinite(array)
    ]

    total_count = int(array.size)

    valid_count = int(valid.size)

    result = {

        "mean": None,

        "minimum": None,

        "maximum": None,

        "median": None,

        "standardDeviation": None,

        "totalPixelCount":
            total_count,

        "validPixelCount":
            valid_count,

        "calculatedAt":
            utc_now()
    }

    if valid_count > 0:

        result.update({

            "mean":
                float(np.mean(valid)),

            "minimum":
                float(np.min(valid)),

            "maximum":
                float(np.max(valid)),

            "median":
                float(np.median(valid)),

            "standardDeviation":
                float(np.std(valid, ddof=0))
        })

        for key in (
                "mean",
                "minimum",
                "maximum",
                "median",
                "standardDeviation"
        ):

            if not np.isfinite(result[key]):

                raise ResultValidationError(
                    "Non-finite statistical result"
                )

    return result


def sample_summary(stats):

    total = stats["totalPixelCount"]

    valid = stats["validPixelCount"]

    invalid = total - valid

    return {

        "sampleKind":
            SAMPLE_KIND,

        "totalGridPointCount":
            total,

        "validGridPointCount":
            valid,

        "invalidGridPointCount":
            invalid,

        "validGridPointPercentage":
            100.0 * valid / total,

        "invalidGridPointPercentage":
            100.0 * invalid / total,

        "hasValidObservations":
            valid > 0
    }


def result_acquisition_timestamps(stack):

    import numpy as np
    import pandas as pd

    raw = acquisition_timestamps(stack)

    keep_bands = np.asarray(
        stack.keep_bands
    )

    if (
            keep_bands.ndim != 1
            or not np.issubdtype(
        keep_bands.dtype,
        np.integer
    )
    ):

        raise ResultValidationError(
            "Invalid eligible acquisition indices"
        )

    if (
            np.any(keep_bands < 0)
            or np.any(keep_bands >= len(raw))
    ):

        raise ResultValidationError(
            "Eligible acquisition index outside SAR stack"
        )

    if len(np.unique(keep_bands)) != len(keep_bands):

        raise ResultValidationError(
            "Duplicate eligible acquisition indices"
        )

    timestamps = raw[keep_bands]

    scientific_dates = pd.DatetimeIndex(

        pd.to_datetime(
            stack.slc_datetimes,
            utc=True,
            errors="raise"
        )
    )

    if not timestamps.normalize().equals(
            scientific_dates.normalize()
    ):

        raise ResultValidationError(
            "Scientific acquisition date alignment mismatch"
        )

    return timestamps


def validate_result_matrix(stack, values):

    import numpy as np

    matrix = np.asarray(
        values,
        dtype=np.float64
    )

    timestamps = result_acquisition_timestamps(
        stack
    )

    expected_shape = (

        int(stack.n_sm_points),

        len(timestamps)
    )

    if matrix.ndim != 2:

        raise ResultValidationError(
            "Expected two-dimensional scientific results"
        )

    if matrix.shape != expected_shape:

        raise ResultValidationError(
            "Grid-point by acquisition matrix mismatch"
        )

    if matrix.shape[0] == 0:

        raise ResultValidationError(
            "Scientific output contains no grid points"
        )

    if matrix.shape[1] == 0:

        raise ResultValidationError(
            "Scientific output contains no acquisitions"
        )

    return matrix, timestamps


def statistics_by_acquisition(stack, values):

    matrix, timestamps = validate_result_matrix(

        stack,

        values
    )

    acquisition_dates = dates(
        timestamps
    )

    track_id = str(stack.track)

    results = []

    for index, acquisition_date in enumerate(
            acquisition_dates
    ):

        stats = statistics(
            matrix[:, index]
        )

        results.append({

            "trackId":
                track_id,

            "acquisitionDate":
                acquisition_date,

            "sampleKind":
                SAMPLE_KIND,

            "statistics":
                stats,

            "sampleSummary":
                sample_summary(stats)
        })

    return results


def write_json_atomic(path, payload):

    path = shared_path(path)

    shared_directory(

        path.parent,

        create=True
    )

    temporary = path.with_name(

        f".{path.name}.{uuid.uuid4().hex}.tmp"
    )

    try:

        with temporary.open(

                "x",

                encoding="utf-8"

        ) as file:

            json.dump(

                payload,

                file,

                ensure_ascii=False,

                allow_nan=False,

                indent=2
            )

            file.flush()

            os.fsync(
                file.fileno()
            )

        temporary.replace(path)

    finally:

        temporary.unlink(
            missing_ok=True
        )

    return path


def export_acquisition_results(
        manifest,
        stack,
        values,
        measurement_unit,
        algorithm_version
):

    import numpy as np

    if (
            not isinstance(measurement_unit, str)
            or not measurement_unit.strip()
    ):

        raise ResultValidationError(
            "Scientific measurement unit is required"
        )

    if (
            not isinstance(algorithm_version, str)
            or not algorithm_version.strip()
    ):

        raise ResultValidationError(
            "Algorithm version is required"
        )

    aoi_code = validate_aoi_code(
        manifest["aoiCode"]
    )

    execution_id = validate_component(
        manifest["executionId"]
    )

    attempt_id = validate_component(
        manifest["processingAttemptId"]
    )

    track_id = str(stack.track)

    sensor = manifest["sensor"]

    if sensor not in ("S1", "NISAR"):

        raise ResultValidationError(
            "Invalid result sensor"
        )

    if str(stack.sensor) != sensor:

        raise ResultValidationError(
            "Scientific result sensor mismatch"
        )

    expected_directory = shared_path(

        ROOT
        / "results"
        / aoi_code
        / sensor
        / execution_id
        / attempt_id
    )

    actual_directory = shared_directory(

        manifest["resultsDirectory"],

        create=True
    )

    if expected_directory != actual_directory:

        raise ResultValidationError(
            "Unexpected results directory"
        )

    matrix, timestamps = validate_result_matrix(

        stack,

        values
    )

    acquisition_dates = dates(
        timestamps
    )

    # Use a unique directory for this track export.
    # Preserve the original track ID in the metadata.

    track_directory = shared_directory(

        actual_directory
        / f"track-{uuid.uuid4().hex}",

        create=True
    )

    output_files = []

    for index, acquisition_date in enumerate(
            acquisition_dates
    ):

        column = matrix[:, index]

        generated_at = utc_now()

        stats = statistics(column)

        summary = sample_summary(stats)

        # Preserve scientific values and their order.
        # Non-finite observations become JSON null.

        observations = [

            float(value)
            if np.isfinite(value)
            else None

            for value in column
        ]

        payload = {

            "manifestVersion":
                RESULT_MANIFEST_VERSION,

            "outputType":
                "SOIL_MOISTURE",

            "aoiCode":
                aoi_code,

            "executionId":
                execution_id,

            "processingAttemptId":
                attempt_id,

            "satelliteMission":
                manifest["satelliteMission"],

            "sensor":
                sensor,

            "trackId":
                track_id,

            "targetDate":
                manifest["targetDate"],

            "acquisitionDate":
                acquisition_date,

            "historicalStartDate":
                manifest["historicalStartDate"],

            "historicalEndDate":
                manifest["historicalEndDate"],

            "minimumDryAcquisitions":
                manifest["minimumDryAcquisitions"],

            "algorithmVersion":
                algorithm_version,

            "imageId":
                manifest["imageId"],

            "measurementUnit":
                measurement_unit,

            "generatedAt":
                generated_at,

            "sampleKind":
                SAMPLE_KIND,

            "statistics":
                stats,

            "sampleSummary":
                summary,

            "values":
                observations
        }

        output = (

                track_directory
                / f"soil-moisture-{index:06d}.json"
        )

        write_json_atomic(

            output,

            payload
        )

        integrity = describe_file(output)

        output_files.append({

            "outputType":
                "SOIL_MOISTURE",

            "outputFormat":
                "JSON",

            "relativePath":
                integrity["relativePath"],

            "trackId":
                track_id,

            "acquisitionDate":
                acquisition_date,

            "generatedAt":
                generated_at,

            "validatedAt":
                integrity["validatedAt"],

            "sizeBytes":
                integrity["sizeBytes"],

            "checksum":
                integrity["sha256"],

            "coordinateReferenceSystem":
                None,

            "measurementUnit":
                measurement_unit,

            "validated":
                True,

            "sampleKind":
                SAMPLE_KIND,

            "statistics":
                stats,

            "sampleSummary":
                summary
        })

        event(

            "process",

            "RUNNING",

            executionId=execution_id,

            aoiCode=aoi_code,

            trackId=track_id,

            phase="EXPORT_RESULTS",

            completedUnits=index + 1,

            totalUnits=len(acquisition_dates),

            progressPercentage=round(

                100.0
                * (index + 1)
                / len(acquisition_dates),

                3
            )
        )

    return output_files


def build_track_result(
        assessment,
        output_files,
        started_at,
        completed_at
):

    if not assessment["meetsMinimum"]:

        raise ResultValidationError(
            "Track has insufficient dry acquisitions"
        )

    if not output_files:

        raise ResultValidationError(
            "Track has no exported results"
        )

    track_id = assessment["trackId"]

    result_dates = []

    for output in output_files:

        if output["trackId"] != track_id:

            raise ResultValidationError(
                "Output track mismatch"
            )

        if output.get("validated") is not True:

            raise ResultValidationError(
                "Output has not been validated"
            )

        result_dates.append(
            output["acquisitionDate"]
        )

    if len(set(result_dates)) != len(result_dates):

        raise ResultValidationError(
            "Duplicate acquisition results"
        )

    if not set(result_dates).issubset(

            set(
                assessment["sarAcquisitionDates"]
            )
    ):

        raise ResultValidationError(
            "Result acquisition outside original SAR dates"
        )

    return {

        "trackId":
            track_id,

        "status":
            "COMPLETED",

        "sarAcquisitionDates":
            assessment["sarAcquisitionDates"],

        "dryAcquisitionDates":
            assessment["dryAcquisitionDates"],

        "resultAcquisitionDates":
            result_dates,

        "startedAt":
            started_at,

        "completedAt":
            completed_at,

        "outputFiles":
            output_files,

        "errorMessage":
            None
    }


def write_result_manifest(
        request_manifest,
        track_results,
        algorithm_version,
        started_at
):

    tracks = list(
        track_results
    )

    if not tracks:

        raise ResultValidationError(
            "No scientific track results"
        )

    expected_ids = {

        track["trackId"]

        for track in request_manifest["tracks"]
    }

    actual_ids = [

        track["trackId"]

        for track in tracks
    ]

    if len(set(actual_ids)) != len(actual_ids):

        raise ResultValidationError(
            "Duplicate track result"
        )

    if set(actual_ids) != expected_ids:

        raise ResultValidationError(
            "Result manifest does not contain all requested tracks"
        )

    if any(

            track["status"] != "COMPLETED"

            for track in tracks
    ):

        raise ResultValidationError(
            "Not all scientific tracks completed successfully"
        )

    output_files = [

        output

        for track in tracks

        for output in track["outputFiles"]
    ]

    if not output_files:

        raise ResultValidationError(
            "No validated scientific output files"
        )

    completed_at = utc_now()

    payload = {

        "manifestVersion":
            RESULT_MANIFEST_VERSION,

        "executionId":
            request_manifest["executionId"],

        "processingAttemptId":
            request_manifest["processingAttemptId"],

        "aoiCode":
            request_manifest["aoiCode"],

        "satelliteMission":
            request_manifest["satelliteMission"],

        "sensor":
            request_manifest["sensor"],

        "targetDate":
            request_manifest["targetDate"],

        "historicalStartDate":
            request_manifest["historicalStartDate"],

        "historicalEndDate":
            request_manifest["historicalEndDate"],

        "minimumDryAcquisitions":
            request_manifest["minimumDryAcquisitions"],

        "imageId":
            request_manifest["imageId"],

        "algorithmVersion":
            algorithm_version,

        "status":
            "COMPLETED",

        "requestedAt":
            request_manifest["processingRequestedAt"],

        "startedAt":
            started_at,

        "completedAt":
            completed_at,

        "validatedAt":
            utc_now(),

        "trackResults":
            tracks,

        "additionalOutputFiles":
            [],

        "errorMessage":
            None
    }

    manifest_path = write_json_atomic(

        request_manifest["resultManifest"],

        payload
    )

    integrity = describe_file(
        manifest_path
    )

    return {

        "executionId":
            request_manifest["executionId"],

        "processingAttemptId":
            request_manifest["processingAttemptId"],

        "aoiCode":
            request_manifest["aoiCode"],

        "resultManifest":
            str(manifest_path),

        "resultManifestRelativePath":
            integrity["relativePath"],

        "resultManifestSha256":
            integrity["sha256"],

        "trackCount":
            len(tracks),

        "outputFileCount":
            len(output_files),

        "resultsWithValidObservations":
            sum(

                1

                for output in output_files

                if output["statistics"]["validPixelCount"] > 0
            )
    }