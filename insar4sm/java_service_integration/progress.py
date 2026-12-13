"""Structured progress events for Java Management."""

import json
import math
import time

from datetime import datetime, timezone
from threading import RLock


PREFIX = "INSAR4SM_EVENT "

_OUTPUT_LOCK = RLock()


def utc_now():

    return datetime.now(timezone.utc).isoformat().replace(
        "+00:00",
        "Z"
    )


def event(stage, status, **fields):

    if not isinstance(stage, str) or not stage.strip():

        raise ValueError("Invalid progress stage")

    if not isinstance(status, str) or not status.strip():

        raise ValueError("Invalid progress status")

    if "timestamp" in fields:

        raise ValueError("Timestamp is automatically generated")

    payload = {

        "stage": stage,

        "status": status,

        "timestamp": utc_now(),

        **fields
    }

    serialized = json.dumps(

        payload,

        allow_nan=False,

        ensure_ascii=True,

        separators=(",", ":")
    )

    with _OUTPUT_LOCK:

        print(
            PREFIX + serialized,
            flush=True
        )


def validate_nonnegative(value, name):

    if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or value < 0
    ):

        raise ValueError(
            f"Invalid {name}"
        )

    return value


class ProgressReporter:

    def __init__(
            self,
            stage,
            execution_id=None,
            aoi_code=None,
            track_id=None,
            satellite_mission=None
    ):

        if not isinstance(stage, str) or not stage.strip():

            raise ValueError("Invalid progress stage")

        self.stage = stage

        self.context = {

            key: value

            for key, value in {

                "executionId": execution_id,

                "aoiCode": aoi_code,

                "trackId": track_id,

                "satelliteMission": satellite_mission

            }.items()

            if value is not None
        }

        self.started_at = None

        self.started_monotonic = None

        self.finished_monotonic = None

        self.finished = False

        self.lock = RLock()

    def elapsed_seconds(self):

        if self.started_monotonic is None:

            return 0.0

        end = (

            self.finished_monotonic

            if self.finished_monotonic is not None

            else time.monotonic()
        )

        return max(
            0.0,
            end - self.started_monotonic
        )

    def _emit(self, status, **fields):

        payload = {

            **self.context,

            **fields,

            "elapsedSeconds": round(
                self.elapsed_seconds(),
                3
            )
        }

        if self.started_at is not None:

            payload["startedAt"] = self.started_at

        event(
            self.stage,
            status,
            **payload
        )

    def _require_active(self):

        if self.started_monotonic is None:

            raise RuntimeError(
                "Progress stage has not started"
            )

        if self.finished:

            raise RuntimeError(
                "Progress stage has already finished"
            )

    def start(self, **fields):

        with self.lock:

            if self.started_monotonic is not None:

                raise RuntimeError(
                    "Progress stage has already started"
                )

            self.started_at = utc_now()

            self.started_monotonic = time.monotonic()

            self._emit(
                "STARTED",
                **fields
            )

    def update(
            self,
            completed=None,
            total=None,
            **fields
    ):

        with self.lock:

            self._require_active()

            if completed is not None:

                validate_nonnegative(
                    completed,
                    "completed units"
                )

                fields["completedUnits"] = completed

            if total is not None:

                validate_nonnegative(
                    total,
                    "total units"
                )

                fields["totalUnits"] = total

            if completed is not None and total is not None:

                if completed > total:

                    raise ValueError(
                        "Completed units exceed total units"
                    )

                if total > 0:

                    fields["progressPercentage"] = round(

                        100.0 * completed / total,

                        3
                    )

            self._emit(
                "RUNNING",
                **fields
            )

    def download(
            self,
            downloaded_bytes,
            total_bytes=None,
            bytes_per_second=None,
            dataset=None
    ):

        with self.lock:

            self._require_active()

            if type(downloaded_bytes) is not int:

                raise ValueError(
                    "Downloaded bytes must be an integer"
                )

            validate_nonnegative(
                downloaded_bytes,
                "downloaded bytes"
            )

            fields = {

                "downloadedBytes": downloaded_bytes
            }

            if dataset is not None:

                fields["dataset"] = dataset

            if total_bytes is not None:

                if type(total_bytes) is not int:

                    raise ValueError(
                        "Total bytes must be an integer"
                    )

                validate_nonnegative(
                    total_bytes,
                    "total bytes"
                )

                if downloaded_bytes > total_bytes:

                    raise ValueError(
                        "Downloaded bytes exceed total bytes"
                    )

                fields["totalBytes"] = total_bytes

                if total_bytes > 0:

                    fields["progressPercentage"] = round(

                        100.0
                        * downloaded_bytes
                        / total_bytes,

                        3
                    )

            if bytes_per_second is not None:

                validate_nonnegative(
                    bytes_per_second,
                    "download speed"
                )

                fields["bytesPerSecond"] = round(
                    bytes_per_second,
                    3
                )

                if (
                        total_bytes is not None
                        and bytes_per_second > 0
                ):

                    fields["estimatedRemainingSeconds"] = round(

                        (
                                total_bytes - downloaded_bytes
                        ) / bytes_per_second,

                        3
                    )

            self._emit(
                "RUNNING",
                **fields
            )

    def reused(
            self,
            dataset,
            size_bytes=None,
            **fields
    ):

        with self.lock:

            self._require_active()

            if size_bytes is not None:

                if type(size_bytes) is not int:

                    raise ValueError(
                        "Dataset size must be an integer"
                    )

                validate_nonnegative(
                    size_bytes,
                    "dataset size"
                )

                fields["sizeBytes"] = size_bytes

            self._emit(

                "REUSED",

                dataset=dataset,

                **fields
            )

    def warning(
            self,
            warning_code,
            **fields
    ):

        with self.lock:

            self._require_active()

            self._emit(

                "WARNING",

                warningCode=warning_code,

                **fields
            )

    def complete(self, **fields):

        self._finish(
            "COMPLETED",
            **fields
        )

    def insufficient_data(
            self,
            reason_code,
            **fields
    ):

        self._finish(

            "INSUFFICIENT_DATA",

            reasonCode=reason_code,

            **fields
        )

    def credentials_required(
            self,
            provider,
            **fields
    ):

        with self.lock:

            self._require_active()

            self._emit(

                "CREDENTIALS_REQUIRED",

                provider=provider,

                **fields
            )

    def fail(
            self,
            error_code,
            **fields
    ):

        self._finish(

            "FAILED",

            errorCode=error_code,

            **fields
        )

    def cancel(self, **fields):

        self._finish(
            "CANCELLED",
            **fields
        )

    def _finish(self, status, **fields):

        with self.lock:

            self._require_active()

            self.finished_monotonic = time.monotonic()

            self.finished = True

            self._emit(

                status,

                completedAt=utc_now(),

                **fields
            )