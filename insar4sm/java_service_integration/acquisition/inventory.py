"""Dataset integrity utilities for Java Service Integration."""

import hashlib
import hmac
import re

from datetime import datetime, timezone

from ..configuration import ROOT, shared_file

from ..progress import utc_now


HASH_BLOCK_SIZE = 1024 * 1024

CHECKSUM_ALGORITHM = "SHA-256"


SUPPORTED_DATASET_TYPES = frozenset({

    "DEM",

    "ERA5_LAND",

    "SENTINEL_1",

    "NISAR",

    "SOILGRIDS_CLAY",

    "SOILGRIDS_SAND"
})


class DatasetIntegrityError(IOError):
    """Dataset is missing, invalid or modified."""


def file_signature(metadata):

    return (

        metadata.st_dev,

        metadata.st_ino,

        metadata.st_size,

        metadata.st_mtime_ns,

        metadata.st_ctime_ns
    )


def normalize_checksum(checksum):

    if not isinstance(checksum, str):

        raise ValueError(
            "Invalid dataset checksum"
        )

    checksum = checksum.strip().lower()

    if checksum.startswith("sha256:"):

        checksum = checksum[7:]

    if not re.fullmatch(
            r"[a-f0-9]{64}",
            checksum
    ):

        raise ValueError(
            "Expected SHA-256 checksum"
        )

    return checksum


def describe_file(path):

    import os

    path = shared_file(path)

    before = path.stat()

    if before.st_size <= 0:

        raise DatasetIntegrityError(
            "Dataset file is empty"
        )

    digest = hashlib.sha256()

    with path.open("rb") as file:

        opened = os.fstat(
            file.fileno()
        )

        if file_signature(before) != file_signature(opened):

            raise DatasetIntegrityError(
                "Dataset changed before validation"
            )

        for chunk in iter(

                lambda: file.read(HASH_BLOCK_SIZE),

                b""
        ):

            digest.update(chunk)

        finished = os.fstat(
            file.fileno()
        )

    after = path.stat()

    if not (

            file_signature(before)

            == file_signature(finished)

            == file_signature(after)
    ):

        raise DatasetIntegrityError(
            "Dataset changed during validation"
        )

    checksum = digest.hexdigest()

    return {

        "relativePath":
            path.relative_to(
                ROOT.resolve()
            ).as_posix(),

        "sizeBytes":
            after.st_size,

        "checksum":
            checksum,

        "sha256":
            checksum,

        "checksumAlgorithm":
            CHECKSUM_ALGORITHM,

        "lastModifiedAt":
            datetime.fromtimestamp(

                after.st_mtime,

                tz=timezone.utc

            ).isoformat().replace(
                "+00:00",
                "Z"
            ),

        "validatedAt":
            utc_now()
    }


def verify_file(
        path,
        expected_checksum=None,
        expected_size=None
):

    if expected_checksum is None and expected_size is None:

        raise ValueError(
            "Expected checksum or file size is required"
        )

    if expected_size is not None:

        if type(expected_size) is not int or expected_size <= 0:

            raise ValueError(
                "Invalid expected dataset size"
            )

    if expected_checksum is not None:

        expected_checksum = normalize_checksum(
            expected_checksum
        )

    metadata = describe_file(path)

    if expected_size is not None:

        if metadata["sizeBytes"] != expected_size:

            raise DatasetIntegrityError(
                "Dataset size mismatch"
            )

    if expected_checksum is not None:

        if not hmac.compare_digest(

                metadata["sha256"],

                expected_checksum
        ):

            raise DatasetIntegrityError(
                "Dataset SHA-256 mismatch"
            )

    return metadata


def verify_registered_dataset(
        relative_path,
        expected_checksum,
        expected_size
):

    from pathlib import Path

    if not isinstance(relative_path, str):

        raise ValueError(
            "Invalid dataset relative path"
        )

    supplied = Path(relative_path)

    if supplied.is_absolute():

        raise ValueError(
            "Absolute dataset paths are forbidden"
        )

    if ".." in supplied.parts:

        raise ValueError(
            "Invalid dataset path"
        )

    return verify_file(

        ROOT / supplied,

        expected_checksum=expected_checksum,

        expected_size=expected_size
    )


def describe_dataset(
        path,
        dataset_type,
        source,
        aoi_code=None,
        reused=False,
        metadata=None
):

    from ..configuration import validate_aoi_code

    if dataset_type not in SUPPORTED_DATASET_TYPES:

        raise ValueError(
            "Unsupported dataset type"
        )

    if not isinstance(source, str) or not source.strip():

        raise ValueError(
            "Dataset source is required"
        )

    if aoi_code is not None:

        validate_aoi_code(aoi_code)

    if type(reused) is not bool:

        raise ValueError(
            "Invalid dataset reuse status"
        )

    result = describe_file(path)

    result.update({

        "datasetType":
            dataset_type,

        "source":
            source,

        "reused":
            reused
    })

    if aoi_code is not None:

        result["aoiCode"] = aoi_code

    if metadata is not None:

        if not isinstance(metadata, dict):

            raise ValueError(
                "Invalid additional dataset metadata"
            )

        reserved = set(result).union({

            "aoiCode"
        })

        if reserved.intersection(metadata):

            raise ValueError(
                "Additional metadata cannot overwrite integrity fields"
            )

        result.update(metadata)

    return result


def describe_files(paths):

    results = []

    known_paths = set()

    for path in paths:

        metadata = describe_file(path)

        relative_path = metadata["relativePath"]

        if relative_path in known_paths:

            raise DatasetIntegrityError(
                "Duplicate dataset path"
            )

        known_paths.add(relative_path)

        results.append(metadata)

    return results