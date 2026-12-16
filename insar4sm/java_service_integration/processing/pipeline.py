"""Scientific processing adapter for Java Service Integration."""

from ..configuration import (
    minimum,
    shared_file,
    shared_directory,
    PROCESSING_GRID_SIZE_METERS,
    PRECIPITATION_HISTORY_DAYS
)

from ..acquisition.dry_acquisitions import (
    open_stack,
    assess
)

from ..acquisition.inventory import verify_file

from ..progress import event, utc_now

from .results import (
    export_acquisition_results,
    build_track_result,
    write_result_manifest
)


SOIL_MOISTURE_UNIT = "%"


class ProcessingValidationError(ValueError):
    """Invalid scientific processing input or output."""


class InsufficientScientificDataError(
    ProcessingValidationError
):
    """The selected track has no usable scientific observations."""


class InsufficientDryAcquisitionsError(
    InsufficientScientificDataError
):
    """Insufficient dry acquisitions for scientific processing."""


def validate_assessment(
        assessment,
        expected_track
):

    for key in (
            "trackId",
            "sarAcquisitionDates",
            "dryAcquisitionDates"
    ):

        if assessment[key] != expected_track[key]:

            raise ProcessingValidationError(
                f"Scientific assessment mismatch: {key}"
            )


def invert_stack(
        stack,
        min_dry,
        grid_size=PROCESSING_GRID_SIZE_METERS,
        ds_flag=True
):

    import numpy as np

    from joblib import Parallel, delayed

    from insar4sm.sm_estimation_funcs import (
        sm_estimation
    )

    minimum(min_dry)

    if type(ds_flag) is not bool:

        raise ProcessingValidationError(
            "Invalid distributed scatterer flag"
        )

    assessment = assess(
        stack,
        min_dry
    )

    if not assessment["meetsMinimum"]:

        raise InsufficientDryAcquisitionsError(
            "Insufficient dry acquisitions"
        )

    if stack.n_dry_bands < 1:

        raise ProcessingValidationError(
            "Original inversion requires internal dry bands"
        )

    track_id = str(stack.track)

    event(
        "process",
        "RUNNING",
        trackId=track_id,
        phase="CALCULATE_INSAR_STACK"
    )

    # Original scientific interferometric processing.

    stack.calc_insar_stack()

    event(
        "process",
        "RUNNING",
        trackId=track_id,
        phase="CREATE_PROCESSING_GRID"
    )

    # Original scientific grid construction.

    stack.calc_grid(
        grid_size=grid_size
    )

    point_count = int(
        stack.n_sm_points
    )

    acquisition_count = len(
        stack.slc_datetimes
    )

    if point_count <= 0:

        raise InsufficientScientificDataError(
            "Scientific grid contains no processing points"
        )

    if acquisition_count <= 0:

        raise InsufficientScientificDataError(
            "No eligible acquisitions for inversion"
        )

    event(
        "process",
        "RUNNING",
        trackId=track_id,
        phase="SOIL_MOISTURE_ESTIMATION",
        totalPoints=point_count,
        acquisitionCount=acquisition_count
    )

    # Preserve the original scientific inversion call.

    values = Parallel(
        n_jobs=stack.CPUs
    )(

        delayed(sm_estimation)(
            stack,
            index,
            False,
            None,
            ds_flag
        )

        for index in range(point_count)
    )

    values = np.asarray(
        values,
        dtype=float
    )

    expected_shape = (
        point_count,
        acquisition_count
    )

    if values.shape != expected_shape:

        raise ProcessingValidationError(
            "Unexpected scientific output shape"
        )

    # Do not report a successful track if no daily mean can be produced.
    # No extra scientific threshold is introduced: finite observations
    # are already exactly what the original export uses for statistics.
    if not np.isfinite(values).any():

        raise InsufficientScientificDataError(
            "No finite soil moisture observations"
        )

    event(
        "process",
        "RUNNING",
        trackId=track_id,
        phase="INVERSION_COMPLETED",
        totalPoints=point_count,
        completedPoints=point_count,
        acquisitionCount=acquisition_count,
        finiteValueCount=int(
            np.isfinite(values).sum()
        ),
        missingValueCount=int(
            (~np.isfinite(values)).sum()
        )
    )

    return values, assessment


def resolve_exact_input(
        descriptor,
        expected_directory=None
):

    if not isinstance(descriptor, dict):

        raise ProcessingValidationError(
            "Missing exact input descriptor"
        )

    required_fields = (
        "path",
        "sha256",
        "sizeBytes"
    )

    for field in required_fields:

        if field not in descriptor:

            raise ProcessingValidationError(
                f"Missing input descriptor field: {field}"
            )

    path = shared_file(
        descriptor["path"]
    )

    if expected_directory is not None:

        directory = shared_directory(
            expected_directory
        )

        if not path.is_relative_to(directory):

            raise ProcessingValidationError(
                "Input lies outside the expected dataset directory"
            )

    verify_file(
        path,
        expected_checksum=descriptor["sha256"],
        expected_size=descriptor["sizeBytes"]
    )

    return path


def prepare_track(
        manifest,
        track,
        n_cpus=1
):

    if type(n_cpus) is not int or n_cpus < 1:

        raise ProcessingValidationError(
            "Invalid CPU count"
        )

    min_dry = minimum(
        manifest["minimumDryAcquisitions"]
    )

    if "stackFile" not in track:

        raise ProcessingValidationError(
            "Exact SAR stack descriptor is required"
        )

    if "meteoFile" not in track:

        raise ProcessingValidationError(
            "Exact ERA5 descriptor is required"
        )

    stack_file = resolve_exact_input(
        track["stackFile"],
        manifest["sarDirectory"]
    )

    meteo_file = resolve_exact_input(
        track["meteoFile"],
        manifest["era5Directory"]
    )

    aoi = shared_file(
        manifest["aoiFile"]
    )

    sand = shared_file(
        manifest["sandFile"]
    )

    clay = shared_file(
        manifest["clayFile"]
    )

    export_directory = shared_directory(
        manifest["resultsDirectory"],
        create=True
    )

    event(
        "process",
        "RUNNING",
        executionId=manifest["executionId"],
        aoiCode=manifest["aoiCode"],
        trackId=track["trackId"],
        phase="PREPARE_SCIENTIFIC_INPUTS"
    )

    stack = open_stack(
        stack_file=stack_file,
        aoi=aoi,
        meteo=meteo_file,
        sand=sand,
        clay=clay,
        export_dir=export_directory,
        n_cpus=n_cpus,
        days_back=PRECIPITATION_HISTORY_DAYS
    )

    if str(stack.sensor) != manifest["sensor"]:

        raise ProcessingValidationError(
            "Scientific stack sensor mismatch"
        )

    assessment = assess(
        stack,
        min_dry
    )

    validate_assessment(
        assessment,
        track
    )

    if not assessment["meetsMinimum"]:

        raise InsufficientDryAcquisitionsError(
            "Validated track no longer satisfies "
            "minimum dry acquisitions"
        )

    return stack


def process_track(
        manifest,
        track,
        n_cpus=1
):

    started_at = utc_now()

    stack = prepare_track(
        manifest,
        track,
        n_cpus=n_cpus
    )

    values, assessment = invert_stack(
        stack,
        manifest["minimumDryAcquisitions"],
        grid_size=PROCESSING_GRID_SIZE_METERS,
        ds_flag=True
    )

    return {
        "stack": stack,
        "values": values,
        "assessment": assessment,
        "startedAt": started_at,
        "completedAt": utc_now()
    }


def process_manifest(manifest):

    if not isinstance(manifest, dict):

        raise ProcessingValidationError(
            "Invalid processing manifest"
        )

    started_at = utc_now()

    tracks = manifest.get("tracks")

    if (
            manifest.get("satelliteMission") != "NISAR"
            or manifest.get("sensor") != "NISAR"
    ):

        raise ProcessingValidationError(
            "Only NISAR is supported by this integration"
        )

    if not isinstance(tracks, list) or len(tracks) != 1:

        raise ProcessingValidationError(
            "Exactly one selected track is required for scientific processing"
        )

    algorithm_version = manifest.get(
        "algorithmVersion"
    )

    if (
            not isinstance(algorithm_version, str)
            or not algorithm_version.strip()
    ):

        raise ProcessingValidationError(
            "Scientific algorithm version is required"
        )

    n_cpus = manifest.get(
        "nCPUs",
        1
    )

    if type(n_cpus) is not int or n_cpus < 1:

        raise ProcessingValidationError(
            "Invalid CPU count"
        )

    execution_id = manifest["executionId"]

    attempt_id = manifest["processingAttemptId"]

    aoi_code = manifest["aoiCode"]

    minimum(
        manifest["minimumDryAcquisitions"]
    )

    # Validate all exact SAR and ERA5 inputs before
    # starting scientific processing.

    track_ids = set()

    for track in tracks:

        if not isinstance(track, dict):

            raise ProcessingValidationError(
                "Invalid track descriptor"
            )

        track_id = track.get("trackId")

        if not isinstance(track_id, str) or not track_id.strip():

            raise ProcessingValidationError(
                "Track ID is required"
            )

        if track_id in track_ids:

            raise ProcessingValidationError(
                "Duplicate track ID"
            )

        track_ids.add(track_id)

        resolve_exact_input(
            track.get("stackFile"),
            manifest["sarDirectory"]
        )

        resolve_exact_input(
            track.get("meteoFile"),
            manifest["era5Directory"]
        )

    # Check required auxiliary files.

    for key in (
            "aoiFile",
            "demFile",
            "sandFile",
            "clayFile"
    ):

        shared_file(
            manifest[key]
        )

    shared_directory(
        manifest["resultsDirectory"],
        create=True
    )

    event(
        "process",
        "RUNNING",
        executionId=execution_id,
        processingAttemptId=attempt_id,
        aoiCode=aoi_code,
        phase="SCIENTIFIC_PROCESSING_STARTED",
        totalTracks=len(tracks),
        completedTracks=0
    )

    track_results = []

    for index, track in enumerate(tracks):

        track_id = track["trackId"]

        event(
            "process",
            "RUNNING",
            executionId=execution_id,
            aoiCode=aoi_code,
            trackId=track_id,
            phase="TRACK_PROCESSING_STARTED",
            totalTracks=len(tracks),
            completedTracks=index
        )

        # Execute the original scientific workflow.

        processed = process_track(
            manifest,
            track,
            n_cpus=n_cpus
        )

        # Export scientific observations and statistics.

        output_files = export_acquisition_results(
            manifest=manifest,
            stack=processed["stack"],
            values=processed["values"],
            measurement_unit=SOIL_MOISTURE_UNIT,
            algorithm_version=algorithm_version
        )

        # Prepare validated track metadata.

        track_result = build_track_result(
            assessment=processed["assessment"],
            output_files=output_files,
            started_at=processed["startedAt"],
            completed_at=utc_now()
        )

        track_results.append(
            track_result
        )

        event(
            "process",
            "RUNNING",
            executionId=execution_id,
            aoiCode=aoi_code,
            trackId=track_id,
            phase="TRACK_COMPLETED",
            totalTracks=len(tracks),
            completedTracks=index + 1,
            progressPercentage=round(
                100.0 * (index + 1) / len(tracks),
                3
            )
        )

        del processed

    event(
        "process",
        "RUNNING",
        executionId=execution_id,
        aoiCode=aoi_code,
        phase="WRITE_RESULT_MANIFEST"
    )

    return write_result_manifest(
        request_manifest=manifest,
        track_results=track_results,
        algorithm_version=algorithm_version,
        started_at=started_at
    )
