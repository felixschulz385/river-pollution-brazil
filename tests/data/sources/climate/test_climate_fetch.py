from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import xarray as xr

from river_pollution_brazil.cli.main import main as data_cli_main
from river_pollution_brazil.data.sources.climate.core import Climate
from river_pollution_brazil.data.sources.climate.fetch.common import (
    ERA5_YEARS,
    ClimateCredentialsError,
    load_cds_credentials,
    load_download_manifest,
    manifest_path_for,
    retrieve_batched_dataset,
)
from river_pollution_brazil.data.sources.climate.fetch.era5_land_daily import (
    DATASET as DAILY_DATASET,
)
from river_pollution_brazil.data.sources.climate.fetch.era5_land_daily import (
    build_era5_land_daily_request,
    fetch_era5_land_daily,
)
from river_pollution_brazil.data.sources.climate.fetch.era5_land_hourly import (
    DATASET as HOURLY_DATASET,
)
from river_pollution_brazil.data.sources.climate.fetch.era5_land_hourly import (
    VARIABLES as HOURLY_VARIABLES,
)
from river_pollution_brazil.data.sources.climate.fetch.era5_land_hourly import (
    build_era5_land_hourly_boundary_request,
    build_era5_land_hourly_request,
    fetch_era5_land_hourly,
)
from river_pollution_brazil.data.sources.climate.fetch.verify import (
    ERA5L_VALUE_RANGES,
    VerificationResult,
    verify_era5_grib_batch,
)


def _write_cdsapi(root: Path, contents: str) -> None:
    credentials_path = root / "orchestration" / "secrets" / ".cdsapi"
    credentials_path.parent.mkdir(parents=True, exist_ok=True)
    credentials_path.write_text(contents, encoding="utf-8")


FIRST_YEAR = ERA5_YEARS[0]
SECOND_YEAR = ERA5_YEARS[1]
LAST_YEAR = ERA5_YEARS[-1]
TOTAL_MONTHLY_BATCHES = len(ERA5_YEARS) * 12
HOURLY_RUNNING_LIMIT = 1
DAILY_RUNNING_LIMIT = 40


@pytest.fixture(autouse=True)
def disable_climate_decency_waits(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("river_pollution_brazil.data.sources.climate.fetch.common._decency_wait", lambda *args, **kwargs: None)
    monkeypatch.setattr("river_pollution_brazil.data.sources.climate.fetch.common._worker_wait", lambda *args, **kwargs: None)
    monkeypatch.setattr("river_pollution_brazil.data.sources.climate.fetch.common.ENABLE_PERIODIC_RECHECKS", False)
    monkeypatch.setattr("river_pollution_brazil.data.sources.climate.fetch.common.MAX_ACTIVE_REMOTE_REQUESTS", TOTAL_MONTHLY_BATCHES + 10)


def test_load_cds_credentials_reads_project_secret(tmp_path: Path) -> None:
    _write_cdsapi(
        tmp_path,
        "url: https://cds.climate.copernicus.eu/api\nkey: user:secret\n",
    )

    credentials = load_cds_credentials(root_dir=tmp_path)

    assert credentials == {
        "url": "https://cds.climate.copernicus.eu/api",
        "key": "user:secret",
    }


def test_load_cds_credentials_requires_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Isolate from a real ~/.cdsapirc that may exist on the machine running
    # this test -- load_cds_credentials() falls back to it when the
    # project-local secret is absent, which this test deliberately is.
    monkeypatch.setattr(Path, "home", lambda: tmp_path / "empty-home")

    with pytest.raises(ClimateCredentialsError, match="Missing CDS credentials file"):
        load_cds_credentials(root_dir=tmp_path)


def test_load_cds_credentials_falls_back_to_home_cdsapirc(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_home = tmp_path / "home"
    fake_home.mkdir()
    (fake_home / ".cdsapirc").write_text(
        "url: https://cds.climate.copernicus.eu/api\nkey: user:secret\n", encoding="utf-8"
    )
    monkeypatch.setattr(Path, "home", lambda: fake_home)

    credentials = load_cds_credentials(root_dir=tmp_path / "no-project-secret")

    assert credentials == {
        "url": "https://cds.climate.copernicus.eu/api",
        "key": "user:secret",
    }


def test_load_cds_credentials_rejects_malformed_file(tmp_path: Path) -> None:
    _write_cdsapi(tmp_path, "url=https://cds.climate.copernicus.eu/api\n")

    with pytest.raises(ClimateCredentialsError, match="Malformed CDS credentials file"):
        load_cds_credentials(root_dir=tmp_path)


def test_fetch_era5_land_hourly_builds_expected_yearly_requests(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_cdsapi(
        tmp_path,
        "url: https://cds.climate.copernicus.eu/api\nkey: user:secret\n",
    )
    submit_calls = []

    class DummyRemote:
        def __init__(self, request_id, status="accepted", results_ready=False):
            self.request_id = request_id
            self.status = status
            self.results_ready = results_ready

    class DummyClient:
        def submit(self, dataset, request):
            submit_calls.append((dataset, request))
            return DummyRemote(f"req-{len(submit_calls)}")

    monkeypatch.setattr(
        "river_pollution_brazil.data.sources.climate.fetch.common.create_datastores_client",
        lambda root_dir=".": DummyClient(),
    )

    output_paths = fetch_era5_land_hourly(root_dir=tmp_path)

    # `fetch_era5_land_hourly` submits every month's tiny "boundary" request
    # (the following month's first BOUNDARY_HOURS UTC hours -- see
    # `build_era5_land_hourly_boundary_request`) before its main monthly
    # requests; the returned paths are only the main batches.
    assert output_paths[0].name == f"era5_land_hourly_{FIRST_YEAR}_01.grib"
    assert output_paths[-1].name == f"era5_land_hourly_{LAST_YEAR}_12.grib"
    assert len(output_paths) == TOTAL_MONTHLY_BATCHES
    assert len(submit_calls) == 2 * TOTAL_MONTHLY_BATCHES

    boundary_calls = submit_calls[:TOTAL_MONTHLY_BATCHES]
    main_calls = submit_calls[TOTAL_MONTHLY_BATCHES:]
    assert [call[0] for call in main_calls[:3]] == [HOURLY_DATASET, HOURLY_DATASET, HOURLY_DATASET]
    assert main_calls[0][1]["year"] == [FIRST_YEAR]
    assert main_calls[0][1]["month"] == ["01"]
    assert main_calls[0][1] == build_era5_land_hourly_request(FIRST_YEAR, "01")
    assert boundary_calls[0][1] == build_era5_land_hourly_boundary_request(FIRST_YEAR, "01")

    manifest = load_download_manifest(output_paths[0])
    assert manifest is not None
    assert manifest["status"] == "submitted"
    assert manifest["dataset"] == HOURLY_DATASET
    assert not output_paths[0].exists()


def test_build_era5_land_hourly_boundary_request_targets_following_month_day_one() -> None:
    request = build_era5_land_hourly_boundary_request("2020", "01")

    assert request["year"] == ["2020"]
    assert request["month"] == ["02"]
    assert request["day"] == ["01"]
    assert request["time"] == ["00:00", "01:00", "02:00"]


def test_build_era5_land_hourly_boundary_request_rolls_over_to_next_year() -> None:
    request = build_era5_land_hourly_boundary_request("2020", "12")

    assert request["year"] == ["2021"]
    assert request["month"] == ["01"]
    assert request["day"] == ["01"]


def test_build_era5_land_daily_request_uses_brazil_local_time_zone() -> None:
    request = build_era5_land_daily_request(FIRST_YEAR, 1)

    assert request["time_zone"] == "utc-03:00"


def test_build_era5_land_requests_use_actual_days_in_month() -> None:
    # 2021 is not a leap year: February has 28 days, not 31.
    hourly_request = build_era5_land_hourly_request("2021", "02")
    daily_request = build_era5_land_daily_request("2021", "02")

    assert hourly_request["day"] == [f"{day:02d}" for day in range(1, 29)]
    assert daily_request["day"] == [f"{day:02d}" for day in range(1, 29)]

    # 2020 is a leap year: February has 29 days.
    leap_request = build_era5_land_hourly_request("2020", "02")
    assert leap_request["day"] == [f"{day:02d}" for day in range(1, 30)]


def test_fetch_era5_land_daily_skips_existing_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_cdsapi(
        tmp_path,
        "url: https://cds.climate.copernicus.eu/api\nkey: user:secret\n",
    )
    output_dir = tmp_path / "data" / "climate" / "raw" / "era5_land_daily"
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / f"era5_land_daily_{FIRST_YEAR}_01.grib").write_text("cached", encoding="utf-8")
    manifest_path_for(output_dir / f"era5_land_daily_{FIRST_YEAR}_01.grib").write_text(
        '{\n  "status": "downloaded"\n}',
        encoding="utf-8",
    )
    submit_calls = []

    class DummyRemote:
        def __init__(self, request_id, status="accepted", results_ready=False):
            self.request_id = request_id
            self.status = status
            self.results_ready = results_ready

    class DummyClient:
        def submit(self, dataset, request):
            submit_calls.append((dataset, request))
            return DummyRemote(f"req-{len(submit_calls)}")

    monkeypatch.setattr(
        "river_pollution_brazil.data.sources.climate.fetch.common.create_datastores_client",
        lambda root_dir=".": DummyClient(),
    )

    output_paths = fetch_era5_land_daily(root_dir=tmp_path)

    assert output_paths[0].name == f"era5_land_daily_{FIRST_YEAR}_01.grib"
    assert output_paths[-1].name == f"era5_land_daily_{LAST_YEAR}_12.grib"
    assert len(output_paths) == TOTAL_MONTHLY_BATCHES
    assert len(submit_calls) == TOTAL_MONTHLY_BATCHES - 1
    assert submit_calls[0][1]["year"] == FIRST_YEAR
    assert submit_calls[0][1]["month"] == "02"
    assert submit_calls[10][1]["month"] == "12"
    assert submit_calls[11][1]["year"] == SECOND_YEAR
    assert submit_calls[0][1] == build_era5_land_daily_request(FIRST_YEAR, "02")
    manifest = load_download_manifest(output_paths[1])
    assert manifest is not None
    assert manifest["status"] == "submitted"


def test_fetch_era5_land_daily_does_not_skip_without_success_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_cdsapi(
        tmp_path,
        "url: https://cds.climate.copernicus.eu/api\nkey: user:secret\n",
    )
    output_dir = tmp_path / "data" / "climate" / "raw" / "era5_land_daily"
    output_dir.mkdir(parents=True, exist_ok=True)
    cached_file = output_dir / f"era5_land_daily_{FIRST_YEAR}_01.grib"
    cached_file.write_text("cached", encoding="utf-8")
    manifest_path_for(cached_file).write_text(
        '{\n  "status": "failed"\n}',
        encoding="utf-8",
    )
    submit_calls = []

    class DummyRemote:
        def __init__(self, request_id, status="accepted", results_ready=False):
            self.request_id = request_id
            self.status = status
            self.results_ready = results_ready

    class DummyClient:
        def submit(self, dataset, request):
            submit_calls.append((dataset, request))
            return DummyRemote(f"req-{len(submit_calls)}")

    monkeypatch.setattr(
        "river_pollution_brazil.data.sources.climate.fetch.common.create_datastores_client",
        lambda root_dir=".": DummyClient(),
    )

    fetch_era5_land_daily(root_dir=tmp_path)

    assert submit_calls[0][1]["year"] == FIRST_YEAR
    assert submit_calls[0][1]["month"] == "01"


def test_fetch_era5_land_daily_resumes_and_downloads_successful_job(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_cdsapi(
        tmp_path,
        "url: https://cds.climate.copernicus.eu/api\nkey: user:secret\n",
    )
    output_path = (
        tmp_path
        / "data"
        / "climate"
        / "raw"
        / "era5_land_daily"
        / f"era5_land_daily_{FIRST_YEAR}_01.grib"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path_for(output_path).write_text(
        f'{{\n  "dataset": "derived-era5-land-daily-statistics",\n  "request": {{"year": "{FIRST_YEAR}", "month": "01"}},\n  "request_id": "req-1",\n  "status": "submitted"\n}}',
        encoding="utf-8",
    )
    downloaded_targets = []

    class DummyResults:
        def download(self, target):
            downloaded_targets.append(Path(target))
            Path(target).write_text("grib", encoding="utf-8")
            return target

    class DummyRemote:
        request_id = "req-1"
        status = "successful"
        results_ready = True

        def get_results(self):
            return DummyResults()

        def get_receipt(self):
            return {"request_id": self.request_id}

    submitted = []

    class DummyClient:
        def get_remote(self, request_id):
            assert request_id == "req-1"
            return DummyRemote()

        def submit(self, dataset, request):
            submitted.append((dataset, request))
            request_id = f"req-new-{len(submitted)}"
            return type(
                "SubmittedRemote",
                (),
                {
                    "request_id": request_id,
                    "status": "accepted",
                    "results_ready": False,
                },
            )()

    monkeypatch.setattr(
        "river_pollution_brazil.data.sources.climate.fetch.common.create_datastores_client",
        lambda root_dir=".": DummyClient(),
    )
    monkeypatch.setattr(
        "river_pollution_brazil.data.sources.climate.fetch.era5_land_daily.verify_era5_grib_batch",
        lambda path, bands: VerificationResult(ok=True),
    )

    fetch_era5_land_daily(root_dir=tmp_path)

    manifest = load_download_manifest(output_path)
    assert manifest is not None
    assert manifest["status"] == "downloaded"
    assert manifest["request_id"] == "req-1"
    assert output_path.exists()
    assert len(downloaded_targets) == 1
    assert len(submitted) == TOTAL_MONTHLY_BATCHES - 1


def test_fetch_era5_land_daily_survives_expired_results_and_resubmits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_cdsapi(
        tmp_path,
        "url: https://cds.climate.copernicus.eu/api\nkey: user:secret\n",
    )
    output_path = (
        tmp_path
        / "data"
        / "climate"
        / "raw"
        / "era5_land_daily"
        / f"era5_land_daily_{FIRST_YEAR}_01.grib"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path_for(output_path).write_text(
        f'{{\n  "dataset": "{DAILY_DATASET}",\n  "request": {{"year": "{FIRST_YEAR}", "month": "01"}},\n  "request_id": "req-1",\n  "status": "submitted"\n}}',
        encoding="utf-8",
    )

    class ExpiredResults:
        def download(self, target):
            raise RuntimeError(
                "404 Client Error: Not Found for url: "
                "https://cds.climate.copernicus.eu/api/retrieve/v1/jobs/req-1/results\nresults expired"
            )

    class DummyRemote:
        request_id = "req-1"
        status = "successful"
        results_ready = True

        def get_results(self):
            return ExpiredResults()

        def get_receipt(self):
            return {"request_id": self.request_id}

    submitted = []

    class DummyClient:
        def get_remote(self, request_id):
            assert request_id == "req-1"
            return DummyRemote()

        def submit(self, dataset, request):
            submitted.append((dataset, request))
            return type(
                "SubmittedRemote",
                (),
                {"request_id": f"req-new-{len(submitted)}", "status": "accepted", "results_ready": False},
            )()

    monkeypatch.setattr(
        "river_pollution_brazil.data.sources.climate.fetch.common.create_datastores_client",
        lambda root_dir=".": DummyClient(),
    )

    # Must not raise: an individual batch's expired/failed download should be
    # recorded and rescheduled, not crash the whole fetch run.
    fetch_era5_land_daily(root_dir=tmp_path)

    manifest = load_download_manifest(output_path)
    assert manifest is not None
    # The same cycle's submit loop picks the now-"failed" batch back up and
    # resubmits it with a fresh request_id, mirroring how other download
    # failures are already rescheduled.
    assert manifest["status"] == "submitted"
    assert manifest["request_id"] == "req-new-1"
    assert not output_path.exists()
    assert submitted[0][1]["year"] == FIRST_YEAR
    assert submitted[0][1]["month"] == "01"


def test_fetch_era5_land_daily_marks_rejected_and_retries_when_queue_allows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_cdsapi(
        tmp_path,
        "url: https://cds.climate.copernicus.eu/api\nkey: user:secret\n",
    )
    output_path = (
        tmp_path
        / "data"
        / "climate"
        / "raw"
        / "era5_land_daily"
        / f"era5_land_daily_{FIRST_YEAR}_01.grib"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path_for(output_path).write_text(
        f'{{\n  "dataset": "derived-era5-land-daily-statistics",\n  "request": {{"year": "{FIRST_YEAR}", "month": "01"}},\n  "request_id": "req-old",\n  "status": "submitted"\n}}',
        encoding="utf-8",
    )
    submitted = []

    class RejectedRemote:
        request_id = "req-old"
        status = "rejected"
        results_ready = False

        def get_receipt(self):
            return {"request_id": self.request_id}

    class DummyClient:
        def get_remote(self, request_id):
            if request_id == "req-old":
                return RejectedRemote()
            raise AssertionError(f"Unexpected request_id: {request_id}")

        def submit(self, dataset, request):
            submitted.append((dataset, request))
            return type(
                "SubmittedRemote",
                (),
                {
                    "request_id": "req-new",
                    "status": "accepted",
                    "results_ready": False,
                },
            )()

    monkeypatch.setattr(
        "river_pollution_brazil.data.sources.climate.fetch.common.create_datastores_client",
        lambda root_dir=".": DummyClient(),
    )

    fetch_era5_land_daily(root_dir=tmp_path)

    manifest = load_download_manifest(output_path)
    assert manifest is not None
    assert manifest["status"] == "submitted"
    assert manifest["request_id"] == "req-new"
    assert len(submitted) == TOTAL_MONTHLY_BATCHES
    assert submitted[0][1]["year"] == FIRST_YEAR
    assert submitted[0][1]["month"] == "01"


def test_fetch_era5_land_daily_marks_missing_remote_job_rejected_and_retries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_cdsapi(
        tmp_path,
        "url: https://cds.climate.copernicus.eu/api\nkey: user:secret\n",
    )
    output_path = (
        tmp_path
        / "data"
        / "climate"
        / "raw"
        / "era5_land_daily"
        / f"era5_land_daily_{FIRST_YEAR}_01.grib"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path_for(output_path).write_text(
        f'{{\n  "dataset": "{DAILY_DATASET}",\n  "request": {{"year": "{FIRST_YEAR}", "month": "01"}},\n  "request_id": "req-missing",\n  "status": "submitted"\n}}',
        encoding="utf-8",
    )
    submitted = []

    class DummyClient:
        def get_remote(self, request_id):
            raise RuntimeError("404 Client Error: Not Found for url: https://example.invalid/jobs/req-missing\njob not found")

        def submit(self, dataset, request):
            submitted.append((dataset, request))
            return type(
                "SubmittedRemote",
                (),
                {
                    "request_id": "req-new",
                    "status": "accepted",
                    "results_ready": False,
                },
            )()

    monkeypatch.setattr(
        "river_pollution_brazil.data.sources.climate.fetch.common.create_datastores_client",
        lambda root_dir=".": DummyClient(),
    )

    fetch_era5_land_daily(root_dir=tmp_path)

    manifest = load_download_manifest(output_path)
    assert manifest is not None
    assert manifest["status"] == "submitted"
    assert manifest["request_id"] == "req-new"
    assert manifest["remote_status"] == "accepted"
    assert len(submitted) == TOTAL_MONTHLY_BATCHES


def test_fetch_era5_land_daily_skips_additional_remote_checks_after_running_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_cdsapi(
        tmp_path,
        "url: https://cds.climate.copernicus.eu/api\nkey: user:secret\n",
    )
    output_dir = tmp_path / "data" / "climate" / "raw" / "era5_land_daily"
    output_dir.mkdir(parents=True, exist_ok=True)
    for month in ("01", "02", "03"):
        target = output_dir / f"era5_land_daily_{FIRST_YEAR}_{month}.grib"
        manifest_path_for(target).write_text(
            f'{{\n  "dataset": "{DAILY_DATASET}",\n  "request": {{"year": "{FIRST_YEAR}", "month": "{month}"}},\n  "request_id": "req-{month}",\n  "status": "submitted"\n}}',
            encoding="utf-8",
        )

    checked_request_ids = []

    class RunningRemote:
        def __init__(self, request_id):
            self.request_id = request_id
            self.status = "running"
            self.results_ready = False

    class DummyClient:
        def get_remote(self, request_id):
            checked_request_ids.append(request_id)
            return RunningRemote(request_id)

        def submit(self, dataset, request):
            raise AssertionError("submit should not be called when 150-slot logic is not under test")

    monkeypatch.setattr(
        "river_pollution_brazil.data.sources.climate.fetch.common.create_datastores_client",
        lambda root_dir=".": DummyClient(),
    )
    monkeypatch.setattr("river_pollution_brazil.data.sources.climate.fetch.common.MAX_ACTIVE_REMOTE_REQUESTS", 3)
    monkeypatch.setattr("river_pollution_brazil.data.sources.climate.fetch.common.ENABLE_PERIODIC_RECHECKS", False)

    # fetch_era5_land_daily hardcodes max_running_remote_requests=1 (see
    # era5_land_daily.py), which overrides DATASET_RUNNING_REMOTE_REQUEST_LIMITS
    # entirely -- so the effective running-slot budget here is 1, not the
    # dataset's dict entry.
    fetch_era5_land_daily(root_dir=tmp_path)

    assert checked_request_ids == ["req-01"]


def test_fetch_era5_land_hourly_stops_remote_checks_after_running_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_cdsapi(
        tmp_path,
        "url: https://cds.climate.copernicus.eu/api\nkey: user:secret\n",
    )
    output_dir = tmp_path / "data" / "climate" / "raw" / "era5_land_hourly"
    output_dir.mkdir(parents=True, exist_ok=True)
    for month in ("01", "02", "03"):
        target = output_dir / f"era5_land_hourly_{FIRST_YEAR}_{month}.grib"
        manifest_path_for(target).write_text(
            f'{{\n  "dataset": "{HOURLY_DATASET}",\n  "request": {{"year": ["{FIRST_YEAR}"], "month": ["{month}"]}},\n  "request_id": "req-{month}",\n  "status": "submitted"\n}}',
            encoding="utf-8",
        )
        # `fetch_era5_land_hourly` also submits/checks each month's small
        # boundary request; pre-mark these "submitted" too so the boundary
        # phase doesn't trigger new `submit()` calls the test disallows.
        boundary_target = output_dir / f"era5_land_hourly_boundary_{FIRST_YEAR}_{month}.grib"
        manifest_path_for(boundary_target).write_text(
            f'{{\n  "dataset": "{HOURLY_DATASET}",\n  "request": {{"year": ["{FIRST_YEAR}"], "month": ["{month}"]}},\n  "request_id": "req-b{month}",\n  "status": "submitted"\n}}',
            encoding="utf-8",
        )

    checked_request_ids = []

    class RunningRemote:
        def __init__(self, request_id):
            self.request_id = request_id
            self.status = "running"
            self.results_ready = False

    class DummyClient:
        def get_remote(self, request_id):
            checked_request_ids.append(request_id)
            return RunningRemote(request_id)

        def submit(self, dataset, request):
            raise AssertionError("submit should not be called when remote checks are being short-circuited")

    monkeypatch.setattr(
        "river_pollution_brazil.data.sources.climate.fetch.common.create_datastores_client",
        lambda root_dir=".": DummyClient(),
    )
    monkeypatch.setattr("river_pollution_brazil.data.sources.climate.fetch.common.MAX_ACTIVE_REMOTE_REQUESTS", 3)
    monkeypatch.setattr("river_pollution_brazil.data.sources.climate.fetch.common.ENABLE_PERIODIC_RECHECKS", False)

    fetch_era5_land_hourly(root_dir=tmp_path)

    # Boundary batches are retrieved first, so the boundary phase's own
    # first-running-request short-circuit is checked before the main phase's.
    assert checked_request_ids == ["req-b01", "req-01"]


def test_stale_remote_status_running_does_not_starve_other_batches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_cdsapi(
        tmp_path,
        "url: https://cds.climate.copernicus.eu/api\nkey: user:secret\n",
    )
    output_dir = tmp_path / "data" / "climate" / "raw" / "era5_land_hourly"
    output_dir.mkdir(parents=True, exist_ok=True)

    # A batch that finished downloading and preprocessing long ago, but whose
    # manifest still carries a leftover remote_status: "running" from before
    # it completed -- mirrors a real ghost manifest found in production.
    ghost_target = output_dir / f"era5_land_hourly_{FIRST_YEAR}_01.grib"
    manifest_path_for(ghost_target).write_text(
        f'{{\n'
        f'  "dataset": "{HOURLY_DATASET}",\n'
        f'  "request": {{"year": ["{FIRST_YEAR}"], "month": ["01"]}},\n'
        f'  "request_id": "req-ghost",\n'
        f'  "status": "processed",\n'
        f'  "download_status": "downloaded",\n'
        f'  "preprocess_status": "processed",\n'
        f'  "remote_status": "running"\n'
        f'}}',
        encoding="utf-8",
    )

    # A genuinely still-submitted batch that should still get rechecked.
    submitted_target = output_dir / f"era5_land_hourly_{FIRST_YEAR}_02.grib"
    manifest_path_for(submitted_target).write_text(
        f'{{\n'
        f'  "dataset": "{HOURLY_DATASET}",\n'
        f'  "request": {{"year": ["{FIRST_YEAR}"], "month": ["02"]}},\n'
        f'  "request_id": "req-submitted",\n'
        f'  "status": "submitted",\n'
        f'  "remote_status": "accepted"\n'
        f'}}',
        encoding="utf-8",
    )

    # `fetch_era5_land_hourly`'s boundary phase also has its own 1-request
    # active budget; give it one already-active manifest so it doesn't try
    # to submit a fresh boundary request, which `DummyClient.submit` rejects.
    boundary_submitted_target = output_dir / f"era5_land_hourly_boundary_{FIRST_YEAR}_02.grib"
    manifest_path_for(boundary_submitted_target).write_text(
        f'{{\n'
        f'  "dataset": "{HOURLY_DATASET}",\n'
        f'  "request": {{"year": ["{FIRST_YEAR}"], "month": ["02"]}},\n'
        f'  "request_id": "req-boundary-submitted",\n'
        f'  "status": "submitted",\n'
        f'  "remote_status": "accepted"\n'
        f'}}',
        encoding="utf-8",
    )

    checked_request_ids = []

    class DummyRemote:
        def __init__(self, request_id):
            self.request_id = request_id
            self.status = "accepted"
            self.results_ready = False

    class DummyClient:
        def get_remote(self, request_id):
            checked_request_ids.append(request_id)
            return DummyRemote(request_id)

        def submit(self, dataset, request):
            raise AssertionError("submit should not be called in this scenario")

    monkeypatch.setattr(
        "river_pollution_brazil.data.sources.climate.fetch.common.create_datastores_client",
        lambda root_dir=".": DummyClient(),
    )
    # Only the genuinely-submitted batch is active, so capping the active
    # budget at 1 keeps the submit loop from touching the other ~478 batches
    # without manifests.
    monkeypatch.setattr("river_pollution_brazil.data.sources.climate.fetch.common.MAX_ACTIVE_REMOTE_REQUESTS", 1)
    monkeypatch.setattr("river_pollution_brazil.data.sources.climate.fetch.common.ENABLE_PERIODIC_RECHECKS", False)

    fetch_era5_land_hourly(root_dir=tmp_path)

    assert "req-ghost" not in checked_request_ids
    assert "req-submitted" in checked_request_ids


def test_fetch_era5_land_hourly_skips_fresh_remote_checks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_cdsapi(
        tmp_path,
        "url: https://cds.climate.copernicus.eu/api\nkey: user:secret\n",
    )
    output_dir = tmp_path / "data" / "climate" / "raw" / "era5_land_hourly"
    output_dir.mkdir(parents=True, exist_ok=True)
    target = output_dir / f"era5_land_hourly_{FIRST_YEAR}_01.grib"
    manifest_path_for(target).write_text(
        '{\n'
        f'  "dataset": "{HOURLY_DATASET}",\n'
        f'  "request": {{"year": ["{FIRST_YEAR}"], "month": ["01"]}},\n'
        '  "request_id": "req-01",\n'
        '  "status": "submitted",\n'
        '  "remote_status": "accepted",\n'
        '  "remote_checked_at": "2026-04-24T10:00:00+00:00"\n'
        '}',
        encoding="utf-8",
    )
    # `fetch_era5_land_hourly`'s boundary phase has its own 1-request active
    # budget; give it one already-active, freshly-checked manifest too, so
    # it doesn't try to submit or check a fresh boundary request either.
    boundary_target = output_dir / f"era5_land_hourly_boundary_{FIRST_YEAR}_01.grib"
    manifest_path_for(boundary_target).write_text(
        '{\n'
        f'  "dataset": "{HOURLY_DATASET}",\n'
        f'  "request": {{"year": ["{FIRST_YEAR}"], "month": ["02"]}},\n'
        '  "request_id": "req-boundary-01",\n'
        '  "status": "submitted",\n'
        '  "remote_status": "accepted",\n'
        '  "remote_checked_at": "2026-04-24T10:00:00+00:00"\n'
        '}',
        encoding="utf-8",
    )

    class DummyClient:
        def get_remote(self, request_id):
            raise AssertionError("get_remote should not be called for freshly checked requests")

        def submit(self, dataset, request):
            raise AssertionError("submit should not be called for active requests")

    monkeypatch.setattr(
        "river_pollution_brazil.data.sources.climate.fetch.common.create_datastores_client",
        lambda root_dir=".": DummyClient(),
    )
    monkeypatch.setattr("river_pollution_brazil.data.sources.climate.fetch.common.ENABLE_PERIODIC_RECHECKS", False)
    # Only one manifest (active/submitted) exists among the full year-month
    # range this fetch covers; without capping the active-request budget at
    # that single manifest, the submit loop would try to submit every other
    # (manifest-less) batch in range, which DummyClient.submit rejects --
    # unrelated to what this test actually exercises (skipping a fresh check).
    monkeypatch.setattr("river_pollution_brazil.data.sources.climate.fetch.common.MAX_ACTIVE_REMOTE_REQUESTS", 1)
    monkeypatch.setattr(
        "river_pollution_brazil.data.sources.climate.fetch.common.datetime",
        type(
            "FixedDateTime",
            (),
            {
                "now": staticmethod(lambda tz=None: __import__("datetime").datetime(2026, 4, 24, 10, 5, 0, tzinfo=tz)),
                "fromisoformat": staticmethod(__import__("datetime").datetime.fromisoformat),
            },
        ),
    )

    fetch_era5_land_hourly(root_dir=tmp_path)


def test_fetch_era5_land_daily_defers_new_submissions_when_queue_is_full(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_cdsapi(
        tmp_path,
        "url: https://cds.climate.copernicus.eu/api\nkey: user:secret\n",
    )
    active_target = (
        tmp_path
        / "data"
        / "climate"
        / "raw"
        / "era5_land_daily"
        / f"era5_land_daily_{FIRST_YEAR}_01.grib"
    )
    active_target.parent.mkdir(parents=True, exist_ok=True)
    manifest_path_for(active_target).write_text(
        f'{{\n  "dataset": "derived-era5-land-daily-statistics",\n  "request": {{"year": "{FIRST_YEAR}", "month": "01"}},\n  "request_id": "req-active",\n  "status": "submitted"\n}}',
        encoding="utf-8",
    )
    submit_calls = []

    class ActiveRemote:
        request_id = "req-active"
        status = "accepted"
        results_ready = False

    class DummyClient:
        def get_remote(self, request_id):
            assert request_id == "req-active"
            return ActiveRemote()

        def submit(self, dataset, request):
            submit_calls.append((dataset, request))
            raise AssertionError("submit should not be called when the queue is full")

    monkeypatch.setattr(
        "river_pollution_brazil.data.sources.climate.fetch.common.create_datastores_client",
        lambda root_dir=".": DummyClient(),
    )
    monkeypatch.setattr("river_pollution_brazil.data.sources.climate.fetch.common.MAX_ACTIVE_REMOTE_REQUESTS", 1)

    fetch_era5_land_daily(root_dir=tmp_path)

    assert submit_calls == []
    deferred_manifest = load_download_manifest(
        tmp_path
        / "data"
        / "climate"
        / "raw"
        / "era5_land_daily"
        / f"era5_land_daily_{FIRST_YEAR}_02.grib"
    )
    assert deferred_manifest is None


def test_climate_fetch_routes_supported_subtypes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class Sentinel(list):
        pass

    hourly_output = Sentinel(["hourly"])
    daily_output = Sentinel(["daily"])
    arco_output = Sentinel(["arco"])

    monkeypatch.setattr(
        "river_pollution_brazil.data.sources.climate.fetch.era5_land_hourly.fetch_era5_land_hourly",
        lambda root_dir=".": hourly_output,
    )
    monkeypatch.setattr(
        "river_pollution_brazil.data.sources.climate.fetch.era5_land_daily.fetch_era5_land_daily",
        lambda root_dir=".": daily_output,
    )
    monkeypatch.setattr(
        "river_pollution_brazil.data.sources.climate.fetch.era5_land_arco.fetch_era5_land_arco",
        lambda root_dir=".": arco_output,
    )

    agent = Climate(root_dir=tmp_path)

    assert agent.fetch(subtype="era5_land_hourly") is hourly_output
    assert agent.fetch(subtype="era5_land_daily") is daily_output
    assert agent.fetch(subtype="era5_land_arco") is arco_output
    with pytest.raises(ValueError, match="Unsupported climate fetch subtype"):
        agent.fetch(subtype="unknown")


def test_climate_preprocess_is_not_split_by_subtype(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # era5_land_hourly and era5_land_daily both write into the same shared
    # zarr store, so `preprocess` doesn't take a subtype at all -- it always
    # drains both together (handled inside preprocess_era5_land_worker).
    # era5_land_arco has no separate preprocess stage: opening the ARCO
    # store, aggregating, and writing all happen under `fetch` instead, since
    # (unlike the GRIB path) there's no distinct raw-download step.
    worker_output = object()
    calls = []

    def fake_worker(root_dir=".", stage="all", n_jobs=None):
        calls.append({"root_dir": root_dir, "stage": stage, "n_jobs": n_jobs})
        return worker_output

    monkeypatch.setattr(
        "river_pollution_brazil.data.sources.climate.preprocess.era5_land.preprocess_era5_land_worker",
        fake_worker,
    )

    agent = Climate(root_dir=tmp_path)

    assert agent.preprocess() is worker_output
    assert len(calls) == 1
    assert calls[0]["root_dir"] == tmp_path


def test_climate_fetch_era5_land_arco_does_the_real_work(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    arco_output = object()

    monkeypatch.setattr(
        "river_pollution_brazil.data.sources.climate.preprocess.era5_land_arco.preprocess_era5_land_arco",
        lambda root_dir=".": arco_output,
    )

    agent = Climate(root_dir=tmp_path)

    assert agent.fetch(subtype="era5_land_arco") is arco_output


def test_era5_land_hourly_variables_exclude_arco_covered_vars() -> None:
    assert set(HOURLY_VARIABLES) == {
        "surface_runoff",
        "sub_surface_runoff",
        "potential_evaporation",
    }


def _era5_dataset(bands: dict) -> xr.Dataset:
    return xr.Dataset(
        {
            name: (("time", "latitude", "longitude"), np.asarray(values))
            for name, values in bands.items()
        }
    )


def test_verify_era5_grib_batch_passes_for_reasonable_values(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dataset = _era5_dataset({"2t": np.full((1, 2, 2), 290.0), "2d": np.full((1, 2, 2), 280.0)})
    monkeypatch.setattr("river_pollution_brazil.data.sources.climate.preprocess.era5_land._open_era5_dataset", lambda path: dataset)

    result = verify_era5_grib_batch(tmp_path / "fake.grib", bands=["2t", "2d"])

    assert result.ok
    assert result.errors == []


def test_verify_era5_grib_batch_flags_out_of_range_values(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    lo, hi = ERA5L_VALUE_RANGES["2t"]
    dataset = _era5_dataset({"2t": np.full((1, 2, 2), hi + 50.0)})
    monkeypatch.setattr("river_pollution_brazil.data.sources.climate.preprocess.era5_land._open_era5_dataset", lambda path: dataset)

    result = verify_era5_grib_batch(tmp_path / "fake.grib", bands=["2t"])

    assert not result.ok
    assert "2t" in result.errors[0]
    assert lo is not None  # sanity: bounds are configured for this band


def test_verify_era5_grib_batch_tolerates_ocean_masked_nulls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # ERA5_AREA includes a substantial stretch of ocean, which ERA5-Land
    # (a land-only dataset) legitimately reports as null every batch.
    values = np.full((1, 2, 5), 290.0)
    values[0, 0, :3] = np.nan  # 30% null -- comfortably below MAX_NULL_FRACTION
    dataset = _era5_dataset({"2t": values})
    monkeypatch.setattr("river_pollution_brazil.data.sources.climate.preprocess.era5_land._open_era5_dataset", lambda path: dataset)

    result = verify_era5_grib_batch(tmp_path / "fake.grib", bands=["2t"])

    assert result.ok


def test_verify_era5_grib_batch_flags_null_values_beyond_ocean_margin(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    values = np.full((1, 2, 5), 290.0)
    values[0, :, :] = np.nan
    values[0, 0, 0] = 290.0  # 90% null -- well beyond plausible ocean coverage
    dataset = _era5_dataset({"2t": values})
    monkeypatch.setattr("river_pollution_brazil.data.sources.climate.preprocess.era5_land._open_era5_dataset", lambda path: dataset)

    result = verify_era5_grib_batch(tmp_path / "fake.grib", bands=["2t"])

    assert not result.ok
    assert "null" in result.errors[0]


def test_verify_era5_grib_batch_flags_missing_band(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dataset = _era5_dataset({"2t": np.full((1, 2, 2), 290.0)})
    monkeypatch.setattr("river_pollution_brazil.data.sources.climate.preprocess.era5_land._open_era5_dataset", lambda path: dataset)

    result = verify_era5_grib_batch(tmp_path / "fake.grib", bands=["2t", "swvl1"])

    assert not result.ok
    assert "swvl1" in result.errors[0]


def test_retrieve_batched_dataset_reschedules_then_caps_verification_failures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_cdsapi(
        tmp_path,
        "url: https://cds.climate.copernicus.eu/api\nkey: user:secret\n",
    )
    output_path = tmp_path / "data" / "climate" / "raw" / "verify_test" / "verify_test_only.grib"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path_for(output_path).write_text(
        '{\n  "dataset": "test-dataset",\n  "request": {"batch": "only"},\n  "request_id": "req-1",\n  "status": "submitted"\n}',
        encoding="utf-8",
    )

    get_remote_calls = []

    class DummyResults:
        def download(self, target):
            Path(target).write_text("grib", encoding="utf-8")
            return target

    class DummyRemote:
        request_id = "req-1"
        status = "successful"
        results_ready = True

        def get_results(self):
            return DummyResults()

        def get_receipt(self):
            return {"request_id": self.request_id}

    class DummyClient:
        def get_remote(self, request_id):
            get_remote_calls.append(request_id)
            return DummyRemote()

        def submit(self, dataset, request):
            return type(
                "SubmittedRemote",
                (),
                {"request_id": "req-other", "status": "accepted", "results_ready": False},
            )()

    monkeypatch.setattr(
        "river_pollution_brazil.data.sources.climate.fetch.common.create_datastores_client",
        lambda root_dir=".": DummyClient(),
    )
    # Bypass the remote-recheck cooldown so each run below re-checks the
    # batch immediately, simulating successive worker cycles.
    monkeypatch.setattr("river_pollution_brazil.data.sources.climate.fetch.common._manifest_is_due_for_remote_check", lambda manifest: True)

    def run_once():
        retrieve_batched_dataset(
            root_dir=tmp_path,
            dataset="test-dataset",
            request_factory=lambda **batch: {"batch": batch["batch"]},
            output_subdir="verify_test",
            file_prefix="verify_test",
            batches=[{"batch": "only"}],
            output_name_factory=lambda batch: "verify_test_only.grib",
            verify_batch=lambda path: VerificationResult(ok=False, errors=["2t: out of range"]),
        )

    # A verification failure marks the batch "failed", which the same cycle's
    # submit loop immediately picks up and resubmits (mirroring how any other
    # download failure is already rescheduled) -- so the batch ends each cycle
    # back at "submitted", carrying its verification_attempts count forward.
    run_once()
    manifest = load_download_manifest(output_path)
    assert manifest["status"] == "submitted"
    assert manifest["verification_attempts"] == 1
    assert not output_path.exists()

    run_once()
    manifest = load_download_manifest(output_path)
    assert manifest["status"] == "submitted"
    assert manifest["verification_attempts"] == 2

    run_once()
    manifest = load_download_manifest(output_path)
    assert manifest["status"] == "verification_failed"
    assert manifest["verification_attempts"] == 3

    calls_before_final_check = len(get_remote_calls)
    run_once()
    manifest = load_download_manifest(output_path)
    assert manifest["status"] == "verification_failed"
    assert len(get_remote_calls) == calls_before_final_check


class _DummyJobsPage:
    """Minimal stand-in for `ecmwf.datastores.Jobs` used by the bulk-listing tests."""

    def __init__(self, jobs: list[dict], nxt: "_DummyJobsPage | None" = None) -> None:
        self.json = {"jobs": jobs}
        self.next = nxt


def _write_submitted_manifest(target: Path, request_id: str, batch: str) -> None:
    manifest_path_for(target).write_text(
        f'{{\n  "dataset": "test-dataset",\n  "request": {{"batch": "{batch}"}},\n'
        f'  "request_id": "{request_id}",\n  "status": "submitted"\n}}',
        encoding="utf-8",
    )


def test_retrieve_batched_dataset_resolves_active_requests_from_bulk_listing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_cdsapi(
        tmp_path,
        "url: https://cds.climate.copernicus.eu/api\nkey: user:secret\n",
    )
    output_dir = tmp_path / "data" / "climate" / "raw" / "bulk_test"
    output_dir.mkdir(parents=True, exist_ok=True)
    _write_submitted_manifest(output_dir / "bulk_test_a.grib", "req-a", "a")
    _write_submitted_manifest(output_dir / "bulk_test_b.grib", "req-b", "b")

    get_jobs_calls: list[dict] = []

    class DummyClient:
        def get_jobs(self, **params):
            get_jobs_calls.append(params)
            return _DummyJobsPage(
                [
                    {"jobID": "req-a", "status": "accepted"},
                    {"jobID": "req-b", "status": "running"},
                ]
            )

        def get_remote(self, request_id):
            raise AssertionError(f"get_remote should not be called; got {request_id!r}")

        def submit(self, dataset, request):
            raise AssertionError("submit should not be called for active requests")

    monkeypatch.setattr(
        "river_pollution_brazil.data.sources.climate.fetch.common.create_datastores_client",
        lambda root_dir=".": DummyClient(),
    )
    # Force the cooldown open so both batches are candidates this cycle; the
    # point of the test is that they're still resolved without get_remote.
    monkeypatch.setattr(
        "river_pollution_brazil.data.sources.climate.fetch.common._manifest_is_due_for_remote_check",
        lambda manifest: True,
    )

    retrieve_batched_dataset(
        root_dir=tmp_path,
        dataset="test-dataset",
        request_factory=lambda **batch: {"batch": batch["batch"]},
        output_subdir="bulk_test",
        file_prefix="bulk_test",
        batches=[{"batch": "a"}, {"batch": "b"}],
        output_name_factory=lambda batch: f"bulk_test_{batch['batch']}.grib",
    )

    assert len(get_jobs_calls) == 1
    manifest_a = load_download_manifest(output_dir / "bulk_test_a.grib")
    manifest_b = load_download_manifest(output_dir / "bulk_test_b.grib")
    assert manifest_a["status"] == "submitted"
    assert manifest_a["remote_status"] == "accepted"
    assert manifest_b["remote_status"] == "running"


def test_retrieve_batched_dataset_downloads_finished_request_from_bulk_listing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_cdsapi(
        tmp_path,
        "url: https://cds.climate.copernicus.eu/api\nkey: user:secret\n",
    )
    output_dir = tmp_path / "data" / "climate" / "raw" / "bulk_test"
    output_dir.mkdir(parents=True, exist_ok=True)
    target = output_dir / "bulk_test_done.grib"
    _write_submitted_manifest(target, "req-done", "done")

    get_remote_calls: list[str] = []

    class DummyResults:
        def download(self, dest):
            Path(dest).write_text("grib", encoding="utf-8")
            return dest

    class DummyRemote:
        request_id = "req-done"
        status = "successful"
        results_ready = True

        def get_results(self):
            return DummyResults()

        def get_receipt(self):
            return {"request_id": self.request_id}

    class DummyClient:
        def get_jobs(self, **params):
            return _DummyJobsPage([{"jobID": "req-done", "status": "successful"}])

        def get_remote(self, request_id):
            get_remote_calls.append(request_id)
            return DummyRemote()

        def submit(self, dataset, request):
            raise AssertionError("submit should not be called")

    monkeypatch.setattr(
        "river_pollution_brazil.data.sources.climate.fetch.common.create_datastores_client",
        lambda root_dir=".": DummyClient(),
    )
    # Cooldown firmly shut: a request the listing reports as finished must be
    # picked up anyway, rather than waiting the accepted-recheck cooldown out.
    monkeypatch.setattr(
        "river_pollution_brazil.data.sources.climate.fetch.common._manifest_is_due_for_remote_check",
        lambda manifest: False,
    )

    retrieve_batched_dataset(
        root_dir=tmp_path,
        dataset="test-dataset",
        request_factory=lambda **batch: {"batch": batch["batch"]},
        output_subdir="bulk_test",
        file_prefix="bulk_test",
        batches=[{"batch": "done"}],
        output_name_factory=lambda batch: "bulk_test_done.grib",
        verify_batch=lambda path: VerificationResult(ok=True),
    )

    assert get_remote_calls == ["req-done"]
    manifest = load_download_manifest(target)
    assert manifest["status"] == "downloaded"
    assert target.exists()


def test_retrieve_batched_dataset_falls_back_when_bulk_listing_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_cdsapi(
        tmp_path,
        "url: https://cds.climate.copernicus.eu/api\nkey: user:secret\n",
    )
    output_dir = tmp_path / "data" / "climate" / "raw" / "bulk_test"
    output_dir.mkdir(parents=True, exist_ok=True)
    _write_submitted_manifest(output_dir / "bulk_test_x.grib", "req-x", "x")

    get_remote_calls: list[str] = []

    class ActiveRemote:
        request_id = "req-x"
        status = "accepted"
        results_ready = False

    class DummyClient:
        def get_jobs(self, **params):
            raise RuntimeError("jobs listing temporarily unavailable")

        def get_remote(self, request_id):
            get_remote_calls.append(request_id)
            return ActiveRemote()

        def submit(self, dataset, request):
            raise AssertionError("submit should not be called for active requests")

    monkeypatch.setattr(
        "river_pollution_brazil.data.sources.climate.fetch.common.create_datastores_client",
        lambda root_dir=".": DummyClient(),
    )
    monkeypatch.setattr(
        "river_pollution_brazil.data.sources.climate.fetch.common._manifest_is_due_for_remote_check",
        lambda manifest: True,
    )

    retrieve_batched_dataset(
        root_dir=tmp_path,
        dataset="test-dataset",
        request_factory=lambda **batch: {"batch": batch["batch"]},
        output_subdir="bulk_test",
        file_prefix="bulk_test",
        batches=[{"batch": "x"}],
        output_name_factory=lambda batch: "bulk_test_x.grib",
    )

    # A failed bulk listing degrades to the per-request check rather than
    # stalling the batch.
    assert get_remote_calls == ["req-x"]
    manifest = load_download_manifest(output_dir / "bulk_test_x.grib")
    assert manifest["status"] == "submitted"
    assert manifest["remote_status"] == "accepted"


def test_cli_climate_help_mentions_subtype(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as excinfo:
        data_cli_main(["data", "fetch", "--source", "climate", "--help"])

    assert excinfo.value.code == 0
    assert "--subtype" in capsys.readouterr().out


def test_cli_climate_fetch_routes_subtype(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen = {}

    def fake_fetch(self, subtype="era5_land_hourly"):
        seen["subtype"] = subtype
        seen["root_dir"] = self.root_dir
        return []

    monkeypatch.setattr(Climate, "fetch", fake_fetch)

    exit_code = data_cli_main(
        [
            "data",
            "fetch",
            "--source",
            "climate",
            "--subtype",
            "era5_land_hourly",
            "--root-dir",
            str(tmp_path),
        ]
    )

    assert exit_code == 0
    assert seen == {"subtype": "era5_land_hourly", "root_dir": str(tmp_path)}


def test_cli_climate_preprocess_ignores_fetch_only_subtype_flag(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # `--subtype` only selects a fetch variant; preprocess always drains
    # every GRIB-origin variant together (see preprocess_era5_land_worker),
    # so passing --subtype here must not error and must not be forwarded.
    seen = {}

    def fake_preprocess(self, stage="all", n_jobs=None):
        seen["root_dir"] = self.root_dir
        seen["stage"] = stage
        return []

    monkeypatch.setattr(Climate, "preprocess", fake_preprocess)

    exit_code = data_cli_main(
        [
            "data",
            "preprocess",
            "--source",
            "climate",
            "--phase",
            "extract",
            "--skip-dependency-check",
            "--subtype",
            "era5_land_hourly",
            "--root-dir",
            str(tmp_path),
        ]
    )

    assert exit_code == 0
    assert seen == {"root_dir": str(tmp_path), "stage": "all"}


def test_cli_climate_fetch_routes_arco_subtype(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen = {}

    def fake_fetch(self, subtype="era5_land_hourly"):
        seen["subtype"] = subtype
        seen["root_dir"] = self.root_dir
        return []

    monkeypatch.setattr(Climate, "fetch", fake_fetch)

    exit_code = data_cli_main(
        [
            "data",
            "fetch",
            "--source",
            "climate",
            "--subtype",
            "era5_land_arco",
            "--root-dir",
            str(tmp_path),
        ]
    )

    assert exit_code == 0
    assert seen == {"subtype": "era5_land_arco", "root_dir": str(tmp_path)}
