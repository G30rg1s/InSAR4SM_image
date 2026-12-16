"""Command-line entry point for InSAR4SM Java Service Integration."""

import argparse
import json
import sys

from .configuration import aoi_file, validate_period, load_manifest
from .progress import ProgressReporter
from .processing.pipeline import (
    InsufficientScientificDataError, InsufficientDryAcquisitionsError,
)
from .execution_logging import run_logged, log_exception, set_context
from .authentication import (
    Credentials, CredentialsRequiredError, AuthenticationError, verify_providers,
    execute_authenticated_acquisition,
)

EXIT_SUCCESS = 0
EXIT_FAILURE = 1
EXIT_NO_DATA = 2
EXIT_CREDENTIALS_REQUIRED = 3
EXIT_AUTHENTICATION_FAILED = 4
EXIT_NOT_IMPLEMENTED = 5
EXIT_CANCELLED = 130


def create_parser():
    parser = argparse.ArgumentParser(
        prog="insar4sm.java_service_integration",
        description="InSAR4SM Java Service Integration interface",
    )
    subparsers = parser.add_subparsers(dest="operation", required=True)
    subparsers.add_parser("dem").add_argument("--aoi", required=True)
    for operation in ("era5", "sar"):
        command = subparsers.add_parser(operation)
        command.add_argument("--aoi", required=True)
        command.add_argument("--start", required=True)
        command.add_argument("--end", required=True)
        if operation == "sar":
            command.add_argument("--sensor", choices=("NISAR",), required=True)
            command.add_argument("--margin-m", type=int, required=True)
            command.add_argument(
                "--min-acquisitions", type=int, required=True,
                help="Minimum total SAR acquisitions, not dry acquisitions",
            )
    for operation in ("process", "dry-acquisitions", "run"):
        command = subparsers.add_parser(operation)
        command.add_argument("--manifest", required=True)
    command = subparsers.add_parser("authenticate")
    command.add_argument("--sensor", choices=("NISAR",), default="NISAR")
    return parser


def execute_authentication(args):
    credentials = Credentials.from_stream(sys.stdin)
    try:
        return verify_providers(credentials, require_asf=False)
    finally:
        credentials.clear()


def execute_acquisition(args):
    aoi = aoi_file(args.aoi)
    if args.operation != "dem":
        validate_period(args.start, args.end)
    if args.operation == "dem":
        from .acquisition.dem import dem
        return dem(args, aoi)
    if args.operation == "era5":
        from .acquisition.era5 import era5
        return execute_authenticated_acquisition(
            Credentials.from_stream(sys.stdin), "COPERNICUS", lambda: era5(args, aoi)
        )
    if args.operation == "sar":
        from .acquisition.sar import sar
        if args.min_acquisitions < 1:
            raise ValueError("Invalid total SAR acquisition minimum")
        if args.margin_m < 0:
            raise ValueError("Invalid SAR margin")
        return execute_authenticated_acquisition(
            Credentials.from_stream(sys.stdin), "NASA", lambda: sar(args, aoi)
        )
    raise ValueError("Unsupported acquisition operation")


def execute_processing(args):
    from .processing.pipeline import process_manifest
    return process_manifest(load_manifest(args.manifest))


def execute_dry_acquisition_search(args):
    from .configuration import (
        MANIFEST_VERSION, minimum, shared_file, shared_directory,
        validate_aoi_code, validate_sensor, validate_component,
    )
    from .acquisition.dry_acquisitions import open_stack, assess, assess_tracks
    from .processing.pipeline import resolve_exact_input
    from .processing.results import write_json_atomic
    from .progress import event, utc_now

    with shared_file(args.manifest).open(encoding="utf-8") as file:
        manifest = json.load(file)
    if not isinstance(manifest, dict):
        raise ValueError("Invalid dry acquisition manifest")
    if manifest.get("manifestVersion") != MANIFEST_VERSION:
        raise ValueError("Unsupported manifest version")

    aoi_code = validate_aoi_code(manifest["aoiCode"])
    sensor = validate_sensor(manifest["sensor"])
    min_dry = minimum(manifest["minimumDryAcquisitions"])
    execution_id = validate_component(manifest["executionId"])
    aoi = shared_file(aoi_file(aoi_code))
    if shared_file(manifest["aoiFile"]) != aoi:
        raise ValueError("AOI file mismatch")
    sand = shared_file(manifest["sandFile"])
    clay = shared_file(manifest["clayFile"])
    tracks = manifest.get("tracks")
    if not isinstance(tracks, list):
        raise ValueError("Invalid track descriptors")
    n_cpus = manifest.get("nCPUs", 1)
    if type(n_cpus) is not int or n_cpus < 1:
        raise ValueError("Invalid CPU count")

    # Validate descriptors before starting any scientific work.
    inputs = []
    track_ids = set()
    for track in tracks:
        if not isinstance(track, dict):
            raise ValueError("Invalid track descriptor")
        track_id = track.get("trackId")
        if not isinstance(track_id, str) or not track_id.strip():
            raise ValueError("Missing track ID")
        if track_id in track_ids:
            raise ValueError("Duplicate track ID")
        track_ids.add(track_id)
        stack_file = resolve_exact_input(track["stackFile"], manifest["sarDirectory"])
        meteo_file = resolve_exact_input(track["meteoFile"], manifest["era5Directory"])
        inputs.append((track, stack_file, meteo_file))

    export_directory = shared_directory(manifest["assessmentDirectory"], create=True)
    result_path = export_directory / "dry-acquisition-result.json"
    # Each search attempt must have its own assessment directory.
    if result_path.exists():
        raise ValueError("Assessment result already exists; use a new attempt directory")
    started_at = utc_now()
    assessments = []
    for index, (track, stack_file, meteo_file) in enumerate(inputs):
        track_id = track["trackId"]
        event(
            "dry-acquisitions", "RUNNING", executionId=execution_id,
            aoiCode=aoi_code, trackId=track_id, phase="ASSESS_TRACK",
            completedTracks=index, totalTracks=len(tracks),
        )
        stack = open_stack(
            stack_file=stack_file, aoi=aoi, meteo=meteo_file,
            sand=sand, clay=clay, export_dir=export_directory, n_cpus=n_cpus,
        )
        if str(stack.sensor) != sensor or str(stack.track) != track_id:
            raise ValueError("SAR sensor or track mismatch")
        assessment = assess(stack, min_dry)
        assessment["stackFile"] = track["stackFile"]
        assessment["meteoFile"] = track["meteoFile"]
        assessments.append(assessment)
        event(
            "dry-acquisitions", "RUNNING", executionId=execution_id,
            aoiCode=aoi_code, trackId=track_id, phase="TRACK_ASSESSMENT_COMPLETED",
            completedTracks=index + 1, totalTracks=len(tracks),
            dryAcquisitionCount=assessment["dryAcquisitionCount"],
            meetsMinimum=assessment["meetsMinimum"],
        )
        del stack

    summary = assess_tracks(assessments, min_dry)
    result = {
        "manifestVersion": MANIFEST_VERSION, "executionId": execution_id,
        "aoiCode": aoi_code, "sensor": sensor,
        "startedAt": started_at, "completedAt": utc_now(), **summary,
    }
    write_json_atomic(result_path, result)
    return {
        "executionId": execution_id, "aoiCode": aoi_code,
        "assessmentManifest": str(result_path),
        "trackCount": summary["trackCount"],
        "eligibleTrackCount": summary["eligibleTrackCount"],
        "insufficientTrackCount": summary["insufficientTrackCount"],
        "minimumDryAcquisitions": min_dry,
        "allTracksMeetMinimum": summary["allTracksMeetMinimum"],
        "requiresHistoricalExtension": summary["requiresHistoricalExtension"],
        "historicalAvailabilityExhausted": False,
    }


def execute_full_pipeline(args):
    """Run prepared scientific inputs; Java owns acquisition and history extension."""
    return execute_processing(args)


def validate_operation_result(result):
    if not isinstance(result, dict):
        raise RuntimeError("Operation must return a dictionary")
    # Reject invalid JSON before marking the reporter complete.
    json.dumps(result, allow_nan=False)
    return result


def main(argv=None):
    args = create_parser().parse_args(argv)
    set_context(args)
    operation = args.operation
    sensor = getattr(args, "sensor", None)
    satellite_mission = "NISAR" if sensor == "NISAR" else None
    reporter = ProgressReporter(
        stage=operation, aoi_code=getattr(args, "aoi", None),
        satellite_mission=satellite_mission,
    )
    if hasattr(args, "aoi"):
        reporter.context["aoi"] = args.aoi
    try:
        reporter.start()
        reporter.update()
        if operation in ("dem", "era5", "sar"):
            result = execute_acquisition(args)
        elif operation == "authenticate":
            result = execute_authentication(args)
        elif operation == "process":
            result = execute_processing(args)
        elif operation == "dry-acquisitions":
            result = execute_dry_acquisition_search(args)
        elif operation == "run":
            result = execute_full_pipeline(args)
        else:
            raise ValueError("Unsupported operation")
        result = validate_operation_result(result)
        if operation == "authenticate" and not (
                result.get("nasaAuthenticated") is True
                and result.get("copernicusAuthenticated") is True):
            reporter.fail(error_code="AUTHENTICATION_FAILED", **result)
            if "REJECTED" in (result.get("nasaReason"), result.get("copernicusReason")):
                return EXIT_CREDENTIALS_REQUIRED
            return EXIT_AUTHENTICATION_FAILED
        if operation == "sar":
            stack_count = result.get("stack_count")
            if type(stack_count) is not int or stack_count < 0:
                raise RuntimeError("Invalid SAR stack count")
            if stack_count == 0:
                reporter._finish("NO_DATA", **result)
                return EXIT_NO_DATA
        # Insufficient dry acquisitions are a successful assessment,
        # not successful inversion. Java reads requiresHistoricalExtension.
        reporter.complete(**result)
        return EXIT_SUCCESS
    except InsufficientScientificDataError as exc:
        # A genuine lack of usable scientific data is not an infrastructure
        # failure. Java can try the next eligible track before any commit.
        reason = ("INSUFFICIENT_DRY_ACQUISITIONS"
                  if isinstance(exc, InsufficientDryAcquisitionsError)
                  else "NO_USABLE_SCIENTIFIC_OBSERVATIONS")
        reporter.insufficient_data(reason_code=reason)
        return EXIT_NO_DATA
    except CredentialsRequiredError as exc:
        reporter.credentials_required(provider=exc.provider)
        return EXIT_CREDENTIALS_REQUIRED
    except AuthenticationError as exc:
        reporter.fail(error_code="AUTHENTICATION_FAILED", error_type="AuthenticationError",
                      provider=exc.provider, reason=exc.reason, httpStatus=exc.http_status)
        return EXIT_AUTHENTICATION_FAILED
    except NotImplementedError:
        reporter.fail(error_code="NOT_IMPLEMENTED", error_type="NotImplementedError")
        return EXIT_NOT_IMPLEMENTED
    except KeyboardInterrupt:
        reporter.cancel()
        return EXIT_CANCELLED
    except Exception as exc:
        log_exception(exc)
        # Never include raw provider errors or credential values.
        reporter.fail(error_code="OPERATION_FAILED", error_type=type(exc).__name__)
        return EXIT_FAILURE


# ============================================================================
# BEGIN ADDITIONS: NISAR coverage-based batch execution (Java integration)
# ============================================================================

# Keep the original CLI and its scientific operations available. The additional
# commands deliberately separate online acquisition from offline preparation.
BATCH_OPERATIONS = (
    "nisar-batch-acquire", "nisar-batch-coverage", "nisar-batch-local",
    "dem-batch-acquire", "dem-batch-coverage", "dem-batch-local",
    "era5-batch-acquire", "era5-batch-coverage", "era5-batch-local",
)


def create_batch_parser():
    """Define explicit batch commands without changing the original parser."""
    parser = argparse.ArgumentParser(
        prog="insar4sm.java_service_integration",
        description="NISAR batch acquisition and offline preparation commands",
    )
    subparsers = parser.add_subparsers(dest="operation", required=True)
    for operation in BATCH_OPERATIONS:
        command = subparsers.add_parser(operation)
        command.add_argument("--aoi", required=True)
        command.add_argument("--batch-id", required=True)
        if operation.startswith(("nisar-", "era5-")):
            command.add_argument("--start", required=True)
            command.add_argument("--end", required=True)
        if operation.startswith(("nisar-", "dem-")):
            command.add_argument("--margin-m", type=int, required=True)
        if operation.endswith("-acquire"):
            command.add_argument("--batch-aoi-file", required=True)
        if operation.startswith("nisar-"):
            command.add_argument("--sensor", choices=("NISAR",), default="NISAR")
            command.add_argument("--min-acquisitions", type=int, required=True,
                                 help="Minimum total SAR acquisitions, not dry acquisitions")
            if operation.endswith("-acquire"):
                command.add_argument("--max-grid-pixels", type=int, default=4_000_000)
            else:
                command.add_argument("--chip-files", nargs="+", required=True)
            if operation.endswith("-local"):
                command.add_argument("--dem-file", required=True)
    return parser


def execute_batch_operation(args):
    """Invoke exactly one operation; offline commands never read credentials."""
    from .acquisition.sar import (
        acquire_nisar_batch, assess_nisar_batch_coverage,
        sar_from_existing_nisar_data,
    )
    from .acquisition.dem import (
        acquire_dem_batch, assess_dem_batch_coverage, dem_from_existing_batch_data,
    )
    from .acquisition.era5 import (
        acquire_era5_batch, assess_era5_batch_coverage,
        era5_from_existing_batch_data,
    )

    aoi = aoi_file(args.aoi)
    operations = {
        "nisar-batch-acquire": (acquire_nisar_batch, "NASA"),
        "nisar-batch-coverage": (assess_nisar_batch_coverage, None),
        "nisar-batch-local": (sar_from_existing_nisar_data, None),
        "dem-batch-acquire": (acquire_dem_batch, None),
        "dem-batch-coverage": (assess_dem_batch_coverage, None),
        "dem-batch-local": (dem_from_existing_batch_data, None),
        "era5-batch-acquire": (acquire_era5_batch, "COPERNICUS"),
        "era5-batch-coverage": (assess_era5_batch_coverage, None),
        "era5-batch-local": (era5_from_existing_batch_data, None),
    }
    function, provider = operations[args.operation]
    if provider is None:
        return function(args, aoi)
    credentials = Credentials.from_stream(sys.stdin)
    try:
        return execute_authenticated_acquisition(
            credentials, provider, lambda: function(args, aoi)
        )
    finally:
        credentials.clear()


def execute_batch_cli(args):
    """Return structured terminal events and the established CLI exit codes."""
    set_context(args)
    reporter = ProgressReporter(
        stage=args.operation, aoi_code=args.aoi, satellite_mission="NISAR",
    )
    reporter.context["batchId"] = args.batch_id
    try:
        reporter.start()
        reporter.update()
        result = validate_operation_result(execute_batch_operation(args))
        if args.operation == "nisar-batch-acquire":
            count = result.get("chipCount")
            if type(count) is not int or count < 0:
                raise RuntimeError("Invalid GSLC chip count")
            if count == 0:
                reporter._finish("NO_DATA", **result)
                return EXIT_NO_DATA
        if args.operation == "nisar-batch-local":
            count = result.get("stack_count")
            if type(count) is not int or count < 0:
                raise RuntimeError("Invalid SAR stack count")
            if count == 0:
                reporter._finish("NO_DATA", **result)
                return EXIT_NO_DATA
        # A negative coverage assessment is a successful query, not a failed
        # execution. Java must inspect fullyCovered before scheduling an AOI.
        if args.operation.endswith("-coverage"):
            if type(result.get("fullyCovered")) is not bool:
                raise RuntimeError("Invalid coverage assessment")
        reporter.complete(**result)
        return EXIT_SUCCESS
    except CredentialsRequiredError as exc:
        reporter.credentials_required(provider=exc.provider)
        return EXIT_CREDENTIALS_REQUIRED
    except AuthenticationError as exc:
        reporter.fail(error_code="AUTHENTICATION_FAILED", error_type="AuthenticationError",
                      provider=exc.provider, reason=exc.reason, httpStatus=exc.http_status)
        return EXIT_AUTHENTICATION_FAILED
    except NotImplementedError:
        reporter.fail(error_code="NOT_IMPLEMENTED", error_type="NotImplementedError")
        return EXIT_NOT_IMPLEMENTED
    except KeyboardInterrupt:
        reporter.cancel()
        return EXIT_CANCELLED
    except Exception as exc:
        log_exception(exc)
        # Do not expose provider URLs, raw errors or credential values.
        reporter.fail(error_code="OPERATION_FAILED", error_type=type(exc).__name__)
        return EXIT_FAILURE


def main_with_batch_operations(argv=None):
    """Dispatch new commands; preserve all existing CLI operations."""
    arguments = list(sys.argv[1:] if argv is None else argv)
    if arguments and arguments[0] in BATCH_OPERATIONS:
        return execute_batch_cli(create_batch_parser().parse_args(arguments))
    if arguments in (["-h"], ["--help"]):
        create_parser().print_help()
        print("\nAdditional NISAR batch commands:\n")
        create_batch_parser().print_help()
        return EXIT_SUCCESS
    return main(arguments)


# ============================================================================
# END ADDITIONS: NISAR coverage-based batch execution (Java integration)
# ============================================================================


if __name__ == "__main__":
    sys.exit(run_logged(main_with_batch_operations))
