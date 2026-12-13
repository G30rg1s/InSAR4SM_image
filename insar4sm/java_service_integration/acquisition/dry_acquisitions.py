"""Dry acquisition assessment for Java Service Integration."""

from ..configuration import (
    minimum,
    shared_file,
    shared_directory,
    LOWEST_TEMPERATURE_K,
    PRECIPITATION_QUANTILE,
    PRECIPITATION_HISTORY_DAYS
)

from ..progress import event, utc_now


class InsufficientMeteorology(ValueError):
    """Missing or incomplete meteorological observations."""


class DryAcquisitionValidationError(ValueError):
    """Invalid SAR acquisition or dry-date information."""


def acquisition_timestamps(stack):

    import pandas as pd

    timestamps = pd.DatetimeIndex(

        pd.to_datetime(
            stack.stack_data["datetimes"],
            utc=True,
            errors="raise"
        )
    )

    if timestamps.empty or timestamps.hasnans:

        raise DryAcquisitionValidationError(
            "Missing SAR acquisition timestamps"
        )

    if timestamps.has_duplicates:

        raise DryAcquisitionValidationError(
            "Duplicate SAR acquisition timestamps"
        )

    if not timestamps.is_monotonic_increasing:

        raise DryAcquisitionValidationError(
            "SAR acquisitions are not chronological"
        )

    if timestamps.normalize().has_duplicates:

        raise DryAcquisitionValidationError(
            "Multiple acquisitions on the same UTC day"
        )

    return timestamps


def validate_meteorology(stack, days_back):

    import pandas as pd
    import numpy as np

    from insar4sm.prep_meteo import convert_to_df

    raw = acquisition_timestamps(stack)

    days = raw.tz_localize(None).normalize()

    frame = convert_to_df(

        stack.meteo_file,

        stack.AOI
    )

    frame.index = pd.DatetimeIndex(

        pd.to_datetime(
            frame.index,
            utc=True,
            errors="raise"
        )
    ).tz_localize(None)

    if frame.empty or frame.index.hasnans:

        raise InsufficientMeteorology(
            "Missing meteorological observations"
        )

    if frame.index.has_duplicates:

        raise InsufficientMeteorology(
            "Duplicate meteorological timestamps"
        )

    if not frame.index.is_monotonic_increasing:

        raise InsufficientMeteorology(
            "Meteorological timestamps are not chronological"
        )

    required_variables = [

        "tp",

        "skt",

        "swvl1"
    ]

    for variable in required_variables:

        if variable not in frame.columns:

            raise InsufficientMeteorology(
                f"Missing meteorological variable: {variable}"
            )

    # Use the representative orbit hour calculated
    # by the original GEOCODED_stack class.

    orbit = pd.to_timedelta(
        stack.orbit_time
    )

    warm_acquisitions = []

    for day in days:

        acquisition_hour = day + orbit

        required_hours = pd.date_range(

            start=(
                    acquisition_hour
                    - pd.Timedelta(days=days_back)
            ),

            end=acquisition_hour,

            freq="h"
        )

        window = frame.reindex(
            required_hours
        )

        values = window[
            required_variables
        ].to_numpy(dtype=float)

        if not np.isfinite(values).all():

            raise InsufficientMeteorology(
                "Incomplete hourly meteorology for SAR acquisition"
            )

        warm_acquisitions.append(

            bool(

                window["skt"].iloc[-1]
                > LOWEST_TEMPERATURE_K
            )
        )

    return np.asarray(
        warm_acquisitions,
        dtype=bool
    )


def initialize_empty_selection(stack):

    import numpy as np
    import pandas as pd

    stack.keep_bands = np.array(
        [],
        dtype=int
    )

    stack.slc_dates = []

    stack.slc_datetimes = pd.DatetimeIndex([])

    stack.dry_dates = pd.DatetimeIndex([])

    stack.dry_date_sel = None

    stack.nbands = 0

    stack.n_dry_bands = 0

    return stack


def open_stack(
        stack_file,
        aoi,
        meteo,
        sand,
        clay,
        export_dir,
        n_cpus=1,
        days_back=PRECIPITATION_HISTORY_DAYS
):

    import numpy as np

    from insar4sm.geocoded_stack import (
        GEOCODED_stack
    )

    if days_back != PRECIPITATION_HISTORY_DAYS:

        raise ValueError(
            "Original precipitation history must be preserved"
        )

    if type(n_cpus) is not int or n_cpus < 1:

        raise ValueError(
            "Invalid CPU count"
        )

    stack_file = shared_file(
        stack_file
    )

    aoi = shared_file(aoi)

    meteo = shared_file(meteo)

    sand = shared_file(sand)

    clay = shared_file(clay)

    export_dir = shared_directory(

        export_dir,

        create=True
    )

    # Original scientific stack initialization.

    stack = GEOCODED_stack(

        stack_file=str(stack_file),

        projectname="InSAR4SM",

        n_CPUs=n_cpus,

        AOI=str(aoi),

        meteo_file=str(meteo),

        sand=str(sand),

        clay=str(clay),

        days_back=days_back,

        export_dir=str(export_dir)
    )

    track_id = str(stack.track)

    event(

        "dry-acquisitions",

        "RUNNING",

        trackId=track_id,

        phase="VALIDATE_METEOROLOGY"
    )

    warm = validate_meteorology(

        stack,

        days_back
    )

    # The original prepare_datasets method assumes
    # that at least one acquisition survives filtering.

    if not warm.any():

        event(

            "dry-acquisitions",

            "WARNING",

            trackId=track_id,

            warningCode="NO_NON_FROZEN_ACQUISITIONS"
        )

        return initialize_empty_selection(
            stack
        )

    event(

        "dry-acquisitions",

        "RUNNING",

        trackId=track_id,

        phase="PREPARE_DATASETS"
    )

    # Original scientific temperature filtering.

    stack.prepare_datasets(

        lowest_temp_K=LOWEST_TEMPERATURE_K
    )

    expected_bands = np.flatnonzero(warm)

    actual_bands = np.asarray(
        stack.keep_bands
    )

    if not np.array_equal(
            expected_bands,
            actual_bands
    ):

        raise DryAcquisitionValidationError(
            "Scientific temperature selection mismatch"
        )

    event(

        "dry-acquisitions",

        "RUNNING",

        trackId=track_id,

        phase="SELECT_DRY_ACQUISITIONS"
    )

    # Original scientific dry acquisition selection.
    # Do not change the precipitation quantile,
    # temperature threshold or selected dry dates.

    stack.get_dry_SARs(

        lowest_temp_K=LOWEST_TEMPERATURE_K,

        tp_quantile=PRECIPITATION_QUANTILE
    )

    return stack


def dates(values):

    import pandas as pd

    timestamps = pd.DatetimeIndex(

        pd.to_datetime(
            values,
            utc=True,
            errors="raise"
        )
    )

    if timestamps.hasnans:

        raise DryAcquisitionValidationError(
            "Invalid acquisition timestamp"
        )

    return [

        timestamp.isoformat().replace(
            "+00:00",
            "Z"
        )

        for timestamp in timestamps
    ]


def assess(stack, min_dry):

    import numpy as np
    import pandas as pd

    minimum(min_dry)

    raw = acquisition_timestamps(
        stack
    )

    # The scientific algorithm uses normalized dates.
    # Restore their original SAR timestamps.

    day_map = dict(

        zip(
            raw.normalize(),
            raw
        )
    )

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

        raise DryAcquisitionValidationError(
            "Invalid eligible acquisition indices"
        )

    if (
            np.any(keep_bands < 0)
            or np.any(keep_bands >= len(raw))
    ):

        raise DryAcquisitionValidationError(
            "Eligible acquisition index outside SAR stack"
        )

    if len(np.unique(keep_bands)) != len(keep_bands):

        raise DryAcquisitionValidationError(
            "Duplicate eligible acquisition indices"
        )

    eligible = raw[keep_bands]

    dry_days = pd.DatetimeIndex(

        pd.to_datetime(
            stack.dry_dates,
            utc=True,
            errors="raise"
        )
    ).normalize()

    if dry_days.hasnans:

        raise DryAcquisitionValidationError(
            "Invalid dry acquisition dates"
        )

    if dry_days.has_duplicates:

        raise DryAcquisitionValidationError(
            "Duplicate dry acquisition dates"
        )

    dry = []

    for day in dry_days:

        if day not in day_map:

            raise DryAcquisitionValidationError(
                "Dry acquisition not found in SAR stack"
            )

        dry.append(
            day_map[day]
        )

    if not set(dry).issubset(set(eligible)):

        raise DryAcquisitionValidationError(
            "Dry acquisitions are not eligible SAR acquisitions"
        )

    dry = sorted(dry)

    total_count = len(raw)

    eligible_count = len(eligible)

    dry_count = len(dry)

    meets_minimum = dry_count >= min_dry

    reference_acquisition = None

    selected_reference = getattr(

        stack,

        "dry_date_sel",

        None
    )

    if selected_reference is not None:

        reference_day = pd.to_datetime(

            selected_reference,

            format="%Y%m%d",

            utc=True
        ).normalize()

        if reference_day not in day_map:

            raise DryAcquisitionValidationError(
                "Reference acquisition not found"
            )

        reference = day_map[reference_day]

        if reference not in dry:

            raise DryAcquisitionValidationError(
                "Reference acquisition is not a dry acquisition"
            )

        reference_acquisition = dates(
            [reference]
        )[0]

    elif dry_count > 0:

        raise DryAcquisitionValidationError(
            "Missing scientific reference acquisition"
        )

    result = {

        "trackId":
            str(stack.track),

        "sensor":
            str(stack.sensor),

        "sarAcquisitionDates":
            dates(raw),

        "eligibleAcquisitionDates":
            dates(eligible),

        "dryAcquisitionDates":
            dates(dry),

        "referenceAcquisitionDate":
            reference_acquisition,

        "totalAcquisitionCount":
            total_count,

        "eligibleAcquisitionCount":
            eligible_count,

        "dryAcquisitionCount":
            dry_count,

        "excludedAcquisitionCount":
            total_count - eligible_count,

        "minimumDryAcquisitions":
            min_dry,

        "missingDryAcquisitions":
            max(0, min_dry - dry_count),

        "meetsMinimum":
            meets_minimum,

        "requiresHistoricalExtension":
            not meets_minimum,

        "dryAcquisitionPercentage":
            round(
                100.0 * dry_count / eligible_count,
                3
            ) if eligible_count > 0 else None,

        "lowestTemperatureK":
            LOWEST_TEMPERATURE_K,

        "precipitationQuantile":
            PRECIPITATION_QUANTILE,

        "precipitationHistoryDays":
            PRECIPITATION_HISTORY_DAYS,

        "assessedAt":
            utc_now()
    }

    event(

        "dry-acquisitions",

        "RUNNING",

        phase="TRACK_ASSESSED",

        **result
    )

    return result


def assess_tracks(track_assessments, min_dry):

    minimum(min_dry)

    assessments = list(
        track_assessments
    )

    track_ids = set()

    for assessment in assessments:

        track_id = assessment["trackId"]

        if track_id in track_ids:

            raise DryAcquisitionValidationError(
                "Duplicate track assessment"
            )

        if assessment["minimumDryAcquisitions"] != min_dry:

            raise DryAcquisitionValidationError(
                "Inconsistent minimum dry acquisition requirement"
            )

        track_ids.add(track_id)

    eligible_tracks = [

        track

        for track in assessments

        if track["meetsMinimum"]
    ]

    insufficient_tracks = [

        track

        for track in assessments

        if not track["meetsMinimum"]
    ]

    all_tracks_meet_minimum = (

            bool(assessments)

            and not insufficient_tracks
    )

    return {

        "minimumDryAcquisitions":
            min_dry,

        "trackCount":
            len(assessments),

        "eligibleTrackCount":
            len(eligible_tracks),

        "insufficientTrackCount":
            len(insufficient_tracks),

        "allTracksMeetMinimum":
            all_tracks_meet_minimum,

        "requiresHistoricalExtension":
            not all_tracks_meet_minimum,

        "historicalAvailabilityExhausted":
            False,

        "tracks":
            assessments,

        "assessedAt":
            utc_now()
    }