from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from river_pollution_brazil.data.sources.climate.constants import BOUNDARY_HOURS
from river_pollution_brazil.data.sources.climate.fetch.common import (
    load_download_manifest,
    write_download_manifest,
)
from river_pollution_brazil.data.sources.climate.preprocess.era5_land import (
    ERA5_OUTPUT_TIME_INDEX,
    ERA5L_VAR_CONFIG,
    _drop_incomplete_boundary_day,
    _field_band_names,
    _field_valid_datetimes,
    _hourly_boundary_ready,
    _open_era5_dataset,
    bootstrap_era5_store,
    load_or_create_geobox_state,
    prepare_daily_era5_dataset,
    preprocess_era5_land,
    preprocess_era5_land_worker,
    resample_era5l_hourly_to_daily,
    write_dataset_region,
)


def _fake_open_era5_dataset_for_month(path) -> xr.Dataset:
    """Realistic stand-in for `_open_era5_dataset`: returns a full month of
    synthetic hourly data for a main `era5_land_hourly_YYYY_MM.grib` path,
    or `BOUNDARY_HOURS` hours of the following month for its
    `era5_land_hourly_boundary_YYYY_MM.grib` companion -- matching what the
    real fetch pipeline produces for each filename."""
    name = Path(path).name
    boundary_match = re.fullmatch(r"era5_land_hourly_boundary_(\d{4})_(\d{2})\.grib", name)
    if boundary_match:
        year, month = int(boundary_match.group(1)), int(boundary_match.group(2))
        next_year, next_month = (year + 1, 1) if month == 12 else (year, month + 1)
        start = f"{next_year:04d}-{next_month:02d}-01T00:00"
        return _hourly_dataset(start=start, periods=BOUNDARY_HOURS)

    main_match = re.fullmatch(r"era5_land_hourly_(\d{4})_(\d{2})\.grib", name)
    if main_match:
        import calendar

        year, month = int(main_match.group(1)), int(main_match.group(2))
        n_hours = calendar.monthrange(year, month)[1] * 24
        start = f"{year:04d}-{month:02d}-01T00:00"
        return _hourly_dataset(start=start, periods=n_hours)

    raise AssertionError(f"Unexpected path passed to fake _open_era5_dataset: {path}")


def _write_boundary_fixture(raw_dir: Path, year: str, month: str) -> None:
    boundary_path = raw_dir / f"era5_land_hourly_boundary_{year}_{month}.grib"
    boundary_path.write_text("grib", encoding="utf-8")
    write_download_manifest(
        boundary_path,
        dataset="reanalysis-era5-land",
        request={"year": [year], "month": [month]},
        status="downloaded",
    )


def test_field_valid_datetimes_uses_earthkit_default_ls_columns() -> None:
    # earthkit-data's current default `ls()` schema uses "collection.key"
    # column names (e.g. "time.valid_datetime"), not the legacy flat eccodes
    # names ("valid_datetime", "dataDate", ...) this code used to assume.
    metadata = pd.DataFrame(
        {"time.valid_datetime": pd.to_datetime(["2020-01-01T07:00:00"])}
    )
    result = _field_valid_datetimes(metadata)
    assert result.tolist() == [pd.Timestamp("2020-01-01T07:00:00")]


def test_field_valid_datetimes_legacy_fallback_does_not_double_count_step() -> None:
    # Legacy fallback path (no "time.valid_datetime"/"valid_datetime" column):
    # `dataTime` is the GRIB *reference* time and `stepRange`'s end offset
    # must be added on top of it to reach the valid time. Reference 06:00 +
    # a "0-1" (accumulation) step must land on 07:00, not double-add the step.
    metadata = pd.DataFrame(
        {
            "dataDate": [20200101],
            "dataTime": [600],
            "stepRange": ["0-1"],
        }
    )
    result = _field_valid_datetimes(metadata)
    assert result.tolist() == [pd.Timestamp("2020-01-01T07:00:00")]


def test_field_band_names_uses_earthkit_default_ls_columns() -> None:
    metadata = pd.DataFrame({"parameter.variable": ["2t", "tp"]})
    result = _field_band_names(metadata)
    assert result.tolist() == ["2t", "tp"]


class _FakeEra5FieldList:
    """Mimics the tiny slice of earthkit.data.FieldList's interface that
    _open_era5_dataset relies on."""

    def __init__(self, metadata: pd.DataFrame, values: np.ndarray, latitude: np.ndarray, longitude: np.ndarray):
        self._metadata = metadata
        self._values = values
        self._latitude = latitude
        self._longitude = longitude

    def to_fieldlist(self):
        return self

    def ls(self):
        return self._metadata

    def data(self, keys):
        if keys == "lat":
            plane = np.repeat(self._latitude[:, None], len(self._longitude), axis=1)
        elif keys == "lon":
            plane = np.repeat(self._longitude[None, :], len(self._latitude), axis=0)
        else:
            raise ValueError(f"Unsupported key: {keys!r}")
        return np.broadcast_to(plane, (len(self._metadata), *plane.shape))

    def to_numpy(self):
        return self._values

    def close(self):
        pass


def test_open_era5_dataset_maps_fields_by_metadata_not_stream_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Regression test for the reshape/transpose bug: the flat GRIB field
    array must be mapped into (band, time) using the metadata's band/datetime
    columns, not by assuming a band-major message order. Real GRIB streams
    are time-major (all bands for hour 0, then hour 1, ...) - this test uses
    exactly that ordering and would fail against a blind
    `.reshape(len(bands), len(times), ...)`."""
    times = pd.date_range("1985-01-01", periods=3, freq="1h")
    bands = ["2t", "tp"]
    latitude = np.array([1.0, 0.0])
    longitude = np.array([10.0, 11.0])

    rows = []
    planes = []
    for time_idx, valid_time in enumerate(times):
        for band_idx, band in enumerate(bands):
            rows.append({"shortName": band, "valid_datetime": valid_time})
            sentinel = (band_idx + 1) * 1000 + time_idx
            planes.append(np.full((len(latitude), len(longitude)), sentinel, dtype=np.float64))

    metadata = pd.DataFrame(rows)
    values = np.stack(planes, axis=0)
    fake_field_list = _FakeEra5FieldList(metadata, values, latitude, longitude)

    monkeypatch.setattr("earthkit.data.from_source", lambda *args, **kwargs: fake_field_list)

    dataset = _open_era5_dataset(Path("dummy.grib"))

    for time_idx in range(len(times)):
        assert dataset["2t"].isel(time=time_idx, latitude=0, longitude=0).item() == 1000 + time_idx
        assert dataset["tp"].isel(time=time_idx, latitude=0, longitude=0).item() == 2000 + time_idx


def test_open_era5_dataset_rejects_duplicate_band_time_fields(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    times = pd.date_range("1985-01-01", periods=2, freq="1h")
    metadata = pd.DataFrame(
        [
            {"shortName": "2t", "valid_datetime": times[0]},
            {"shortName": "2t", "valid_datetime": times[0]},
        ]
    )
    latitude = np.array([1.0, 0.0])
    longitude = np.array([10.0, 11.0])
    values = np.zeros((2, len(latitude), len(longitude)), dtype=np.float64)
    fake_field_list = _FakeEra5FieldList(metadata, values, latitude, longitude)

    monkeypatch.setattr("earthkit.data.from_source", lambda *args, **kwargs: fake_field_list)

    with pytest.raises(ValueError, match="Duplicate ERA5 fields"):
        _open_era5_dataset(Path("dummy.grib"))


class _FakeCoord:
    def __init__(self, values):
        self.values = np.asarray(values)


class FakeGeoBox:
    def __init__(self, latitude, longitude):
        self.coords = {
            "latitude": _FakeCoord(latitude),
            "longitude": _FakeCoord(longitude),
        }


def _hourly_dataset(start: str = "1985-01-01T03:00", periods: int = 48) -> xr.Dataset:
    # Starts at 03:00 UTC (not midnight) so that after the -3h Brazil-local
    # shift `resample_era5l_hourly_to_daily` applies, a 48-hour window
    # buckets into exactly 2 complete local days with no partial-day
    # fragment at either end -- see `BRAZIL_UTC_OFFSET_HOURS`.
    time = pd.date_range(start, periods=periods, freq="1h")
    lat = np.array([-10.0, -11.0], dtype=np.float64)
    lon = np.array([-50.0, -49.0], dtype=np.float64)
    base = np.arange(periods * 2 * 2, dtype=np.float32).reshape(periods, 2, 2)

    return xr.Dataset(
        data_vars={
            "tp": (("time", "latitude", "longitude"), np.ones((periods, 2, 2), dtype=np.float32) * 0.001),
            "2t": (("time", "latitude", "longitude"), 273.15 + base),
            "2d": (("time", "latitude", "longitude"), 270.15 + base),
            "swvl1": (("time", "latitude", "longitude"), np.ones((periods, 2, 2), dtype=np.float32) * 0.2),
            "swvl2": (("time", "latitude", "longitude"), np.ones((periods, 2, 2), dtype=np.float32) * 0.4),
        },
        coords={"time": time, "latitude": lat, "longitude": lon},
    )


def _daily_dataset() -> xr.Dataset:
    time = pd.date_range("1985-02-01", periods=3, freq="1D")
    lat = np.array([-10.0, -11.0], dtype=np.float64)
    lon = np.array([-50.0, -49.0], dtype=np.float64)
    return xr.Dataset(
        data_vars={
            "2t": (("time", "latitude", "longitude"), np.ones((3, 2, 2), dtype=np.float32) * 300.0),
            "2d": (("time", "latitude", "longitude"), np.ones((3, 2, 2), dtype=np.float32) * 295.0),
            "swvl1": (("time", "latitude", "longitude"), np.ones((3, 2, 2), dtype=np.float32) * 0.3),
            "swvl2": (("time", "latitude", "longitude"), np.ones((3, 2, 2), dtype=np.float32) * 0.6),
        },
        coords={"time": time, "latitude": lat, "longitude": lon},
    )


def test_load_or_create_geobox_state_persists_first_dataset_geometry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sample_path = tmp_path / "data" / "climate" / "raw" / "era5_land_hourly" / "era5_land_hourly_1985_01.grib"
    sample_path.parent.mkdir(parents=True, exist_ok=True)
    sample_path.write_text("grib", encoding="utf-8")
    dataset = xr.Dataset(coords={"spatial_ref": xr.DataArray(4326)})
    fake_geobox = FakeGeoBox(latitude=[-10.0, -11.0], longitude=[-50.0, -49.0])

    monkeypatch.setattr(
        "river_pollution_brazil.data.sources.climate.preprocess.era5_land._open_era5_dataset",
        lambda path: dataset,
    )
    monkeypatch.setattr(
        "river_pollution_brazil.data.sources.climate.preprocess.era5_land._extract_geobox_from_dataset",
        lambda ds: fake_geobox,
    )
    monkeypatch.setattr(
        "river_pollution_brazil.data.sources.climate.preprocess.era5_land._extract_spatial_ref_from_dataset",
        lambda ds: 4326,
    )

    state = load_or_create_geobox_state(root_dir=tmp_path, sample_path=sample_path)

    assert state["latitude"].tolist() == [-10.0, -11.0]
    assert state["longitude"].tolist() == [-50.0, -49.0]
    assert state["spatial_ref"] == 4326
    geobox_path = tmp_path / "data" / "climate" / "raw" / "era5_land_hourly" / "geobox.pickle"
    assert geobox_path.exists()
    # No leftover temp file from the atomic write-then-rename.
    assert list(geobox_path.parent.glob("geobox.pickle.tmp-*")) == []


def test_bootstrap_era5_store_creates_coords_only_store_and_missing_variables(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    geobox_state = {
        "geobox": FakeGeoBox(latitude=[-10.0, -11.0], longitude=[-50.0, -49.0]),
        "latitude": np.array([-10.0, -11.0]),
        "longitude": np.array([-50.0, -49.0]),
        "spatial_ref": 4326,
    }

    monkeypatch.setattr(
        "river_pollution_brazil.data.sources.climate.preprocess.era5_land.load_or_create_geobox_state",
        lambda root_dir=".", sample_path=None: geobox_state,
    )

    store_path = bootstrap_era5_store(root_dir=tmp_path)
    opened = xr.open_zarr(store_path, consolidated=False)
    try:
        assert {"time", "latitude", "longitude", "spatial_ref"} == set(opened.coords)
        assert len(opened.time) == len(ERA5_OUTPUT_TIME_INDEX)
        assert {"tp", "2t", "2t_daily_min", "2t_daily_max", "swvl2"} <= set(opened.data_vars)
    finally:
        close = getattr(opened, "close", None)
        if callable(close):
            close()


def test_bootstrap_era5_store_appends_only_missing_variables(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    geobox_state = {
        "geobox": FakeGeoBox(latitude=[-10.0, -11.0], longitude=[-50.0, -49.0]),
        "latitude": np.array([-10.0, -11.0]),
        "longitude": np.array([-50.0, -49.0]),
        "spatial_ref": None,
    }
    monkeypatch.setattr(
        "river_pollution_brazil.data.sources.climate.preprocess.era5_land.load_or_create_geobox_state",
        lambda root_dir=".", sample_path=None: geobox_state,
    )

    store_path = bootstrap_era5_store(root_dir=tmp_path)
    opened = xr.open_zarr(store_path, consolidated=False)
    try:
        drop_vars = [var for var in opened.data_vars if var != "tp"]
        rebuilt = opened.drop_vars(drop_vars)
    finally:
        close = getattr(opened, "close", None)
        if callable(close):
            close()

    rebuilt.to_zarr(store_path, mode="w", zarr_format=3, consolidated=False)

    store_path = bootstrap_era5_store(root_dir=tmp_path)
    reopened = xr.open_zarr(store_path, consolidated=False)
    try:
        assert "tp" in reopened.data_vars
        assert "2t" in reopened.data_vars
        assert "2t_daily_min" in reopened.data_vars
    finally:
        close = getattr(reopened, "close", None)
        if callable(close):
            close()


def test_bootstrap_era5_store_skips_lock_and_geobox_load_when_store_already_complete(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    geobox_state = {
        "geobox": FakeGeoBox(latitude=[-10.0, -11.0], longitude=[-50.0, -49.0]),
        "latitude": np.array([-10.0, -11.0]),
        "longitude": np.array([-50.0, -49.0]),
        "spatial_ref": 4326,
    }
    monkeypatch.setattr(
        "river_pollution_brazil.data.sources.climate.preprocess.era5_land.load_or_create_geobox_state",
        lambda root_dir=".", sample_path=None: geobox_state,
    )
    store_path = bootstrap_era5_store(root_dir=tmp_path)

    # Second call, with the store already fully bootstrapped: the cheap
    # read-only fast path must return without acquiring the store lock or
    # loading geobox state again (both would be wasted work -- and the lock
    # would otherwise serialize every concurrent worker on this no-op call).
    calls = []
    monkeypatch.setattr(
        "river_pollution_brazil.data.sources.climate.preprocess.era5_land.load_or_create_geobox_state",
        lambda root_dir=".", sample_path=None: calls.append(1) or geobox_state,
    )
    monkeypatch.setattr(
        "river_pollution_brazil.data.sources.climate.preprocess.era5_land.climate_file_lock",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("lock should not be acquired")),
    )

    result = bootstrap_era5_store(root_dir=tmp_path)

    assert result == store_path
    assert calls == []


def test_resample_hourly_to_daily_applies_expected_aggregations() -> None:
    daily = resample_era5l_hourly_to_daily(_hourly_dataset(), ERA5L_VAR_CONFIG)

    assert daily.time.size == 2
    assert daily["tp"].isel(time=0, latitude=0, longitude=0).item() == pytest.approx(24.0, abs=1e-4)
    assert daily["2t"].isel(time=0, latitude=0, longitude=0).item() == pytest.approx(46.0, abs=1e-4)
    assert daily["2t_daily_min"].isel(time=0, latitude=0, longitude=0).item() == pytest.approx(0.0)
    assert daily["2t_daily_max"].isel(time=1, latitude=0, longitude=0).item() == pytest.approx(188.0, abs=1e-4)
    assert daily["2t"].attrs["units"] == "degC"


def test_resample_hourly_to_daily_nulls_instantaneous_mean_on_missing_hour() -> None:
    ds = _hourly_dataset()
    ds["2t"][0, 0, 0] = np.nan

    daily = resample_era5l_hourly_to_daily(ds, ERA5L_VAR_CONFIG)

    assert np.isnan(daily["2t"].isel(time=0, latitude=0, longitude=0).item())


def test_resample_hourly_to_daily_buckets_by_brazil_local_day_not_utc() -> None:
    # Brazil local day D (UTC-3) spans UTC [D 03:00, D+1 03:00) -- a single
    # hour at 1985-01-01T02:00 UTC is *before* that cutoff, so it belongs to
    # the *previous* Brazil-local day (1984-12-31), not 1985-01-01.
    time = pd.date_range("1985-01-01T02:00", periods=1, freq="1h")
    ds = xr.Dataset(
        data_vars={"tp": (("time", "latitude", "longitude"), np.array([[[5.0]]], dtype=np.float32))},
        coords={"time": time, "latitude": np.array([-10.0]), "longitude": np.array([-50.0])},
    )

    daily = resample_era5l_hourly_to_daily(ds, ERA5L_VAR_CONFIG)

    assert pd.Timestamp(daily["time"].item()) == pd.Timestamp("1984-12-31")


def _accumulated_sro_dataset(periods: int = 72) -> xr.Dataset:
    """Hourly `sro` as ERA5-Land's GRIB path delivers it: metres accumulated
    since 00:00 UTC of each valid time's own day, reset every midnight, with
    the 00:00 field carrying the previous day's 24-hour total. True per-hour
    increment here is a constant 0.002 m."""
    time = pd.date_range("1985-01-01T00:00", periods=periods, freq="1h")
    hours = time.hour.to_numpy()
    accum = np.where(hours == 0, 0.002 * 24, 0.002 * hours).astype(np.float32)
    return xr.Dataset(
        data_vars={"sro": (("time", "latitude", "longitude"), accum.reshape(periods, 1, 1))},
        coords={"time": time, "latitude": np.array([-10.0]), "longitude": np.array([-50.0])},
    )


def test_resample_hourly_to_daily_deaccumulates_accumulation_vars() -> None:
    ds = _accumulated_sro_dataset()

    daily = resample_era5l_hourly_to_daily(ds, ERA5L_VAR_CONFIG, deaccumulate=True)

    # 24 hourly increments of 0.002 m -> 0.048 m -> 48 mm/day after the x1000 scale.
    assert daily["sro"].sel(time="1985-01-01").isel(latitude=0, longitude=0).item() == pytest.approx(48.0, abs=1e-3)
    assert daily["sro"].sel(time="1985-01-02").isel(latitude=0, longitude=0).item() == pytest.approx(48.0, abs=1e-3)


def test_resample_hourly_to_daily_without_deaccumulate_overcounts_accumulations() -> None:
    ds = _accumulated_sro_dataset()

    daily = resample_era5l_hourly_to_daily(ds, ERA5L_VAR_CONFIG, deaccumulate=False)

    # Summing the raw running accumulations inflates the daily total ~12x.
    assert daily["sro"].sel(time="1985-01-02").isel(latitude=0, longitude=0).item() > 300.0


def test_drop_incomplete_boundary_day_removes_only_earlier_dates() -> None:
    time = pd.to_datetime(["1985-01-31", "1985-02-01", "1985-02-02"])
    ds = xr.Dataset(
        data_vars={"tp": (("time",), np.array([1.0, 2.0, 3.0], dtype=np.float32))},
        coords={"time": time},
    )

    trimmed = _drop_incomplete_boundary_day(ds, pd.Timestamp("1985-02-01"))

    assert list(pd.DatetimeIndex(trimmed["time"].values)) == [
        pd.Timestamp("1985-02-01"),
        pd.Timestamp("1985-02-02"),
    ]


def test_prepare_daily_era5_dataset_writes_daily_values_without_resampling() -> None:
    prepared = prepare_daily_era5_dataset(_daily_dataset())

    assert prepared.time.size == 3
    assert prepared["2t"].isel(time=0, latitude=0, longitude=0).item() == pytest.approx(26.85)
    assert prepared["swvl1"].isel(time=2, latitude=1, longitude=1).item() == pytest.approx(0.3)
    assert "2t_daily_min" not in prepared.data_vars


def test_write_dataset_region_writes_to_matching_month_slice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    geobox_state = {
        "geobox": FakeGeoBox(latitude=[-10.0, -11.0], longitude=[-50.0, -49.0]),
        "latitude": np.array([-10.0, -11.0]),
        "longitude": np.array([-50.0, -49.0]),
        "spatial_ref": None,
    }
    monkeypatch.setattr(
        "river_pollution_brazil.data.sources.climate.preprocess.era5_land.load_or_create_geobox_state",
        lambda root_dir=".", sample_path=None: geobox_state,
    )
    store_path = bootstrap_era5_store(root_dir=tmp_path)

    daily = prepare_daily_era5_dataset(_daily_dataset())
    daily = daily.assign_coords(latitude=geobox_state["latitude"], longitude=geobox_state["longitude"])
    daily = daily.transpose("time", "latitude", "longitude")

    write_dataset_region(daily, store_path)

    opened = xr.open_zarr(store_path, consolidated=False)
    try:
        time_index = pd.DatetimeIndex(opened.time.values)
        target_idx = time_index.get_loc(pd.Timestamp("1985-02-01"))
        assert opened["2t"].isel(time=target_idx, latitude=0, longitude=0).load().item() == pytest.approx(26.85)
        assert np.isnan(opened["2t"].isel(time=0, latitude=0, longitude=0).load().item())
    finally:
        close = getattr(opened, "close", None)
        if callable(close):
            close()


def test_hourly_boundary_ready_requires_downloaded_boundary_file(tmp_path: Path) -> None:
    raw_dir = tmp_path / "data" / "climate" / "raw" / "era5_land_hourly"
    raw_dir.mkdir(parents=True, exist_ok=True)
    main_path = raw_dir / "era5_land_hourly_1985_01.grib"
    main_path.write_text("grib", encoding="utf-8")

    # No boundary file at all yet.
    assert _hourly_boundary_ready(main_path) is False

    boundary_path = raw_dir / "era5_land_hourly_boundary_1985_01.grib"
    boundary_path.write_text("grib", encoding="utf-8")
    write_download_manifest(
        boundary_path,
        dataset="reanalysis-era5-land",
        request={"year": ["1985"], "month": ["02"]},
        status="submitted",
    )
    # Boundary file exists but is still mid-download per its manifest.
    assert _hourly_boundary_ready(main_path) is False

    write_download_manifest(
        boundary_path,
        dataset="reanalysis-era5-land",
        request={"year": ["1985"], "month": ["02"]},
        status="downloaded",
    )
    assert _hourly_boundary_ready(main_path) is True


def test_hourly_boundary_ready_is_always_true_for_daily_subtype(tmp_path: Path) -> None:
    daily_path = tmp_path / "era5_land_daily_1985_01.grib"
    daily_path.write_text("grib", encoding="utf-8")

    assert _hourly_boundary_ready(daily_path) is True


def test_preprocess_era5_land_defers_hourly_file_until_boundary_downloaded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    raw_dir = tmp_path / "data" / "climate" / "raw" / "era5_land_hourly"
    raw_dir.mkdir(parents=True, exist_ok=True)
    target = raw_dir / "era5_land_hourly_1985_01.grib"
    target.write_text("grib", encoding="utf-8")
    write_download_manifest(
        target,
        dataset="reanalysis-era5-land",
        request={"year": ["1985"], "month": ["01"]},
        status="downloaded",
    )
    # No boundary file created -- the main file is otherwise fully ready.

    geobox_state = {
        "geobox": FakeGeoBox(latitude=[-10.0, -11.0], longitude=[-50.0, -49.0]),
        "latitude": np.array([-10.0, -11.0]),
        "longitude": np.array([-50.0, -49.0]),
        "spatial_ref": None,
    }
    monkeypatch.setattr(
        "river_pollution_brazil.data.sources.climate.preprocess.era5_land.load_or_create_geobox_state",
        lambda root_dir=".", sample_path=None: geobox_state,
    )
    monkeypatch.setattr(
        "river_pollution_brazil.data.sources.climate.preprocess.era5_land._open_era5_dataset",
        _fake_open_era5_dataset_for_month,
    )

    with pytest.raises(FileNotFoundError, match="No ERA5 GRIB files ready to preprocess"):
        preprocess_era5_land(root_dir=tmp_path, stage="zarr")

    # The raw file must still be there -- it was never processed.
    assert target.exists()


def test_preprocess_era5_land_processes_files_and_leaves_store_reusable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    raw_dir = tmp_path / "data" / "climate" / "raw" / "era5_land_hourly"
    raw_dir.mkdir(parents=True, exist_ok=True)
    for month in ("01", "02"):
        (raw_dir / f"era5_land_hourly_1985_{month}.grib").write_text("grib", encoding="utf-8")
        _write_boundary_fixture(raw_dir, "1985", month)

    geobox_state = {
        "geobox": FakeGeoBox(latitude=[-10.0, -11.0], longitude=[-50.0, -49.0]),
        "latitude": np.array([-10.0, -11.0]),
        "longitude": np.array([-50.0, -49.0]),
        "spatial_ref": None,
    }
    monkeypatch.setattr(
        "river_pollution_brazil.data.sources.climate.preprocess.era5_land.load_or_create_geobox_state",
        lambda root_dir=".", sample_path=None: geobox_state,
    )
    monkeypatch.setattr(
        "river_pollution_brazil.data.sources.climate.preprocess.era5_land._open_era5_dataset",
        _fake_open_era5_dataset_for_month,
    )
    for month in ("01", "02"):
        write_download_manifest(
            raw_dir / f"era5_land_hourly_1985_{month}.grib",
            dataset="reanalysis-era5-land",
            request={"year": ["1985"], "month": [month]},
            status="downloaded",
        )

    first_store = preprocess_era5_land(root_dir=tmp_path, stage="zarr")

    opened = xr.open_zarr(first_store, consolidated=False)
    try:
        assert "2t_daily_min" in opened.data_vars
        assert opened["tp"].isel(time=0, latitude=0, longitude=0).load().item() == pytest.approx(24.0, abs=1e-4)
    finally:
        close = getattr(opened, "close", None)
        if callable(close):
            close()
    assert not any(raw_dir.glob("*.grib"))


def test_preprocess_era5_land_deletes_raw_file_and_updates_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    raw_dir = tmp_path / "data" / "climate" / "raw" / "era5_land_hourly"
    raw_dir.mkdir(parents=True, exist_ok=True)
    target = raw_dir / "era5_land_hourly_1985_01.grib"
    target.write_text("grib", encoding="utf-8")
    write_download_manifest(
        target,
        dataset="reanalysis-era5-land",
        request={"year": ["1985"], "month": ["01"]},
        status="downloaded",
        request_id="req-1",
    )
    _write_boundary_fixture(raw_dir, "1985", "01")

    geobox_state = {
        "geobox": FakeGeoBox(latitude=[-10.0, -11.0], longitude=[-50.0, -49.0]),
        "latitude": np.array([-10.0, -11.0]),
        "longitude": np.array([-50.0, -49.0]),
        "spatial_ref": None,
    }
    monkeypatch.setattr(
        "river_pollution_brazil.data.sources.climate.preprocess.era5_land.load_or_create_geobox_state",
        lambda root_dir=".", sample_path=None: geobox_state,
    )
    monkeypatch.setattr(
        "river_pollution_brazil.data.sources.climate.preprocess.era5_land._open_era5_dataset",
        _fake_open_era5_dataset_for_month,
    )

    store_path = preprocess_era5_land(root_dir=tmp_path, stage="zarr")
    manifest = load_download_manifest(target)

    assert store_path.exists()
    assert not target.exists()
    assert manifest is not None
    # `_write_preprocess_manifest` advances the top-level "status" through the
    # preprocess lifecycle too (-> "processed"); `download_status` is what
    # retains the original download outcome.
    assert manifest["status"] == "processed"
    assert manifest["download_status"] == "downloaded"
    assert manifest["preprocess_status"] == "processed"
    assert manifest["raw_deleted"] is True
    assert manifest["request_id"] == "req-1"
    assert manifest["processed_store_path"].endswith("era5_land.zarr_nobackup")


def test_preprocess_worker_waits_for_new_downloaded_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    raw_dir = tmp_path / "data" / "climate" / "raw" / "era5_land_hourly"
    raw_dir.mkdir(parents=True, exist_ok=True)

    geobox_state = {
        "geobox": FakeGeoBox(latitude=[-10.0, -11.0], longitude=[-50.0, -49.0]),
        "latitude": np.array([-10.0, -11.0]),
        "longitude": np.array([-50.0, -49.0]),
        "spatial_ref": None,
    }
    monkeypatch.setattr(
        "river_pollution_brazil.data.sources.climate.preprocess.era5_land.load_or_create_geobox_state",
        lambda root_dir=".", sample_path=None: geobox_state,
    )
    monkeypatch.setattr(
        "river_pollution_brazil.data.sources.climate.preprocess.era5_land._open_era5_dataset",
        _fake_open_era5_dataset_for_month,
    )

    waits = {"count": 0}

    def fake_wait(seconds):
        waits["count"] += 1
        if waits["count"] == 1:
            target = raw_dir / "era5_land_hourly_1985_01.grib"
            target.write_text("grib", encoding="utf-8")
            write_download_manifest(
                target,
                dataset="reanalysis-era5-land",
                request={"year": ["1985"], "month": ["01"]},
                status="downloaded",
            )
            _write_boundary_fixture(raw_dir, "1985", "01")

    monkeypatch.setattr("river_pollution_brazil.data.sources.climate.preprocess.era5_land._worker_wait", fake_wait)
    monkeypatch.setattr(
        "river_pollution_brazil.data.sources.climate.preprocess.era5_land._active_download_requests_exist",
        lambda root_dir=".", subtype="era5_land_hourly": waits["count"] == 0,
    )

    store_path = preprocess_era5_land_worker(root_dir=tmp_path, poll_seconds=0, stage="zarr")
    manifest = load_download_manifest(raw_dir / "era5_land_hourly_1985_01.grib")

    assert waits["count"] >= 1
    assert store_path.exists()
    assert manifest is not None
    assert manifest["preprocess_status"] == "processed"
