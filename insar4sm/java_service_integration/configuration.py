"""Execution configuration and manifest validation."""

import json
import re

from pathlib import Path
from datetime import datetime, date, timezone
from dataclasses import dataclass


# Shared Docker storage

ROOT = Path("/data")

FORMAT = "%Y%m%dT%H%M%S"

MANIFEST_VERSION = 1


# Supported satellite missions

SATELLITE_MISSIONS = {
    "SENTINEL_1": "S1",
    "NISAR": "NISAR"
}


# Dry acquisition requirements

MIN_DRY_ACQUISITIONS = 2

MAX_MIN_DRY_ACQUISITIONS = 5

DEFAULT_MIN_DRY_ACQUISITIONS = 2


# Existing scientific configuration

LOWEST_TEMPERATURE_K = 273.15

PRECIPITATION_QUANTILE = 0.2

DRY_DATES_RATIO = 0.3

PRECIPITATION_HISTORY_DAYS = 24

PROCESSING_GRID_SIZE_METERS = 125


def validate_aoi_code(code):

    if not isinstance(code, str):

        raise ValueError("Invalid AOI code")

    if not re.fullmatch(r"AOI-\d+-\d+", code):

        raise ValueError("Invalid AOI code")

    return code


def validate_component(value):

    if not isinstance(value, str):

        raise ValueError("Invalid directory component")

    if not re.fullmatch(
            r"[A-Za-z0-9][A-Za-z0-9_-]{0,100}",
            value
    ):

        raise ValueError("Invalid directory component")

    return value


def shared_path(path):

    root = ROOT.resolve()

    resolved = Path(path).resolve()

    if not resolved.is_relative_to(root):

        raise ValueError(
            "Path outside shared storage"
        )

    return resolved


def shared_file(path):

    path = shared_path(path)

    if not path.is_file():

        raise ValueError(
            "Shared file does not exist"
        )

    return path


def shared_directory(path, create=False):

    path = shared_path(path)

    if create:

        path.mkdir(
            parents=True,
            exist_ok=True
        )

    if not path.is_dir():

        raise ValueError(
            "Shared directory does not exist"
        )

    return path


def aoi_file(code):

    code = validate_aoi_code(code)

    return shared_file(
        ROOT / "aois" / code / "aoi.geojson"
    )


def minimum(value):

    if (
            type(value) is not int
            or not MIN_DRY_ACQUISITIONS
                   <= value
                   <= MAX_MIN_DRY_ACQUISITIONS
    ):

        raise ValueError(
            "Minimum dry acquisitions must be 2–5"
        )

    return value


def validate_sensor(sensor):

    if sensor not in ("S1", "NISAR"):

        raise ValueError("Invalid sensor")

    return sensor


def resolve_sensor(satellite_mission):

    if satellite_mission not in SATELLITE_MISSIONS:

        raise ValueError(
            "Unsupported satellite mission"
        )

    return SATELLITE_MISSIONS[satellite_mission]


def parse_datetime(value):

    if not isinstance(value, str):

        raise ValueError("Invalid datetime")

    if not re.fullmatch(
            r"\d{8}T\d{6}",
            value
    ):

        raise ValueError("Invalid datetime format")

    return datetime.strptime(
        value,
        FORMAT
    ).replace(
        tzinfo=timezone.utc
    )


def parse_iso_datetime(value):

    if not isinstance(value, str):

        raise ValueError("Invalid ISO datetime")

    parsed = datetime.fromisoformat(
        value.replace("Z", "+00:00")
    )

    if parsed.tzinfo is None:

        raise ValueError(
            "Datetime must include timezone information"
        )

    return parsed.astimezone(
        timezone.utc
    )


def parse_date(value):

    if not isinstance(value, str):

        raise ValueError("Invalid date")

    if not re.fullmatch(
            r"\d{4}-\d{2}-\d{2}",
            value
    ):

        raise ValueError("Invalid date format")

    return date.fromisoformat(value)


def validate_period(start, end):

    start_datetime = parse_datetime(start)

    end_datetime = parse_datetime(end)

    if start_datetime >= end_datetime:

        raise ValueError(
            "Historical start must precede end"
        )

    if end_datetime > datetime.now(timezone.utc):

        raise ValueError(
            "Historical end cannot be in the future"
        )


@dataclass(frozen=True)
class ExecutionConfiguration:

    aoi_code: str

    satellite_mission: str

    target_date: date

    historical_start_date: date

    historical_end_date: date

    minimum_dry_acquisitions: int = (
        DEFAULT_MIN_DRY_ACQUISITIONS
    )

    def __post_init__(self):

        validate_aoi_code(
            self.aoi_code
        )

        resolve_sensor(
            self.satellite_mission
        )

        minimum(
            self.minimum_dry_acquisitions
        )

        for value in (
                self.target_date,
                self.historical_start_date,
                self.historical_end_date
        ):

            if type(value) is not date:

                raise ValueError(
                    "Execution dates must be date objects"
                )

        if (
                self.historical_start_date
                > self.historical_end_date
        ):

            raise ValueError(
                "Invalid historical date range"
            )

        if (
                self.historical_end_date
                != self.target_date
        ):

            raise ValueError(
                "Historical end must equal target date"
            )

        if (
                self.target_date
                > datetime.now(timezone.utc).date()
        ):

            raise ValueError(
                "Target date cannot be in the future"
            )

    @property
    def sensor(self):

        return resolve_sensor(
            self.satellite_mission
        )

    @property
    def polarization(self):

        return "VV" if self.sensor == "S1" else "HH"

    @property
    def retain_all_eligible_dry_acquisitions(self):

        return True

    @property
    def automatic_historical_extension(self):

        return True


def validate_track(track, configuration):

    if not isinstance(track, dict):

        raise ValueError(
            "Invalid track configuration"
        )

    track_id = track.get("trackId")

    if not isinstance(track_id, str) or not track_id.strip():

        raise ValueError(
            "Track ID is required"
        )

    sar_dates = track.get("sarAcquisitionDates")

    dry_dates = track.get("dryAcquisitionDates")

    if not isinstance(sar_dates, list):

        raise ValueError(
            "Missing SAR acquisition dates"
        )

    if not isinstance(dry_dates, list):

        raise ValueError(
            "Missing dry acquisition dates"
        )

    sar = [
        parse_iso_datetime(value)
        for value in sar_dates
    ]

    dry = [
        parse_iso_datetime(value)
        for value in dry_dates
    ]

    if len(set(sar)) != len(sar):

        raise ValueError(
            "Duplicate SAR acquisition dates"
        )

    if len(set(dry)) != len(dry):

        raise ValueError(
            "Duplicate dry acquisition dates"
        )

    if not set(dry).issubset(set(sar)):

        raise ValueError(
            "Dry acquisitions must belong to SAR acquisitions"
        )

    if len(dry) < configuration.minimum_dry_acquisitions:

        raise ValueError(
            "Track contains insufficient dry acquisitions"
        )

    for acquisition in sar:

        if not (
                configuration.historical_start_date
                <= acquisition.date()
                <= configuration.historical_end_date
        ):

            raise ValueError(
                "Acquisition outside historical period"
            )

        if acquisition > datetime.now(timezone.utc):

            raise ValueError(
                "Acquisition timestamp is in the future"
            )

    if (
            "totalAcquisitionCount" in track
            and track["totalAcquisitionCount"] != len(sar)
    ):

        raise ValueError(
            "SAR acquisition count mismatch"
        )

    if (
            "dryAcquisitionCount" in track
            and track["dryAcquisitionCount"] != len(dry)
    ):

        raise ValueError(
            "Dry acquisition count mismatch"
        )


def validate_manifest_paths(manifest, configuration, request_path):

    expected_aoi = aoi_file(
        configuration.aoi_code
    )

    actual_aoi = shared_file(
        manifest["aoiFile"]
    )

    if actual_aoi != expected_aoi:

        raise ValueError(
            "Manifest AOI file does not match AOI code"
        )

    for key in (
            "demFile",
            "sandFile",
            "clayFile"
    ):

        shared_file(
            manifest[key]
        )

    for key in (
            "era5Directory",
            "sarDirectory"
    ):

        shared_directory(
            manifest[key]
        )

    execution_id = validate_component(
        manifest["executionId"]
    )

    attempt_id = validate_component(
        manifest["processingAttemptId"]
    )

    expected_results = shared_path(

        ROOT
        / "results"
        / configuration.aoi_code
        / configuration.sensor
        / execution_id
        / attempt_id
    )

    actual_results = shared_path(
        manifest["resultsDirectory"]
    )

    if actual_results != expected_results:

        raise ValueError(
            "Invalid results directory"
        )

    # Java stores batch attempts under processing/batches/<batchId>.
    # Validate the request workspace and require its result manifest beside it.
    request_path = shared_file(request_path)
    processing_root = shared_path(ROOT / "processing")
    if not request_path.is_relative_to(processing_root):
        raise ValueError("Invalid processing request path")

    parts = request_path.relative_to(processing_root).parts
    suffix = (
        configuration.aoi_code,
        configuration.sensor,
        execution_id,
        attempt_id,
        "processing-request.json",
    )
    if parts != suffix:
        if (
            len(parts) != len(suffix) + 2
            or parts[0] != "batches"
            or not re.fullmatch(
                r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}",
                parts[1],
            )
            or parts[2:] != suffix
        ):
            raise ValueError("Invalid processing request path")

    expected_manifest = shared_path(
        request_path.parent / "processing-result.json"
    )

    actual_manifest = shared_path(
        manifest["resultManifest"]
    )

    if actual_manifest != expected_manifest:

        raise ValueError(
            "Invalid result manifest path"
        )


def load_manifest(path):

    with shared_file(path).open(
            encoding="utf-8"
    ) as file:

        manifest = json.load(file)

    if not isinstance(manifest, dict):

        raise ValueError(
            "Manifest must be a JSON object"
        )

    if (
            type(manifest.get("manifestVersion")) is not int
            or manifest["manifestVersion"] != MANIFEST_VERSION
    ):

        raise ValueError(
            "Unsupported manifest version"
        )

    configuration = ExecutionConfiguration(

        aoi_code=manifest["aoiCode"],

        satellite_mission=manifest["satelliteMission"],

        target_date=parse_date(
            manifest["targetDate"]
        ),

        historical_start_date=parse_date(
            manifest["historicalStartDate"]
        ),

        historical_end_date=parse_date(
            manifest["historicalEndDate"]
        ),

        minimum_dry_acquisitions=minimum(
            manifest["minimumDryAcquisitions"]
        )
    )

    sensor = validate_sensor(
        manifest["sensor"]
    )

    if sensor != configuration.sensor:

        raise ValueError(
            "Satellite mission and sensor mismatch"
        )

    if manifest.get(
            "retainAllEligibleDryAcquisitions"
    ) is not True:

        raise ValueError(
            "All eligible dry acquisitions must be retained"
        )

    tracks = manifest.get("tracks")

    if not isinstance(tracks, list) or not tracks:

        raise ValueError(
            "Manifest contains no tracks"
        )

    track_ids = set()

    for track in tracks:

        validate_track(
            track,
            configuration
        )

        track_id = track["trackId"]

        if track_id in track_ids:

            raise ValueError(
                "Duplicate track ID"
            )

        track_ids.add(track_id)

    validate_manifest_paths(
        manifest,
        configuration,
        path
    )

    return manifest