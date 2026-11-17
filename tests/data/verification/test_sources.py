from __future__ import annotations

import json

import pandas as pd

from river_pollution_brazil.data.sources.sensor_data.schema import ASSEMBLED_SENSOR_DATA_PARQUET
from river_pollution_brazil.data.verification.sources import SOURCE_ADAPTERS

# --------------------------------------------------------------------------
# river_network
# --------------------------------------------------------------------------

def test_river_network_list_fetched_absent(tmp_path):
    adapter = SOURCE_ADAPTERS["river_network"]

    listing = adapter.list_fetched(tmp_path)

    assert listing.present == 0
    assert listing.expected == 1


def test_river_network_check_outputs_missing_files(tmp_path):
    adapter = SOURCE_ADAPTERS["river_network"]

    artifacts = adapter.check_outputs(tmp_path)

    assert len(artifacts) == 6
    assert all(not artifact.exists for artifact in artifacts)
    assert all(not artifact.ok for artifact in artifacts)


def test_river_network_check_outputs_flags_duplicate_trench_id(tmp_path):
    river_dir = tmp_path / "data" / "river_network" / "processed"
    river_dir.mkdir(parents=True)
    trenches = pd.DataFrame(
        {
            "trench_id": [1, 1],
            "upstream_node": [1, 2],
            "downstream_node": [2, 3],
            "distance": [1.0, 2.0],
            "system_id": [0, 0],
        }
    )
    trenches.to_parquet(river_dir / "river_network_trenches.parquet", index=False)

    adapter = SOURCE_ADAPTERS["river_network"]
    artifacts = adapter.check_outputs(tmp_path)

    trench_artifact = next(a for a in artifacts if a.label == "river_trenches")
    assert trench_artifact.exists
    uniqueness_check = next(c for c in trench_artifact.checks if c.name == "unique:trench_id")
    assert not uniqueness_check.ok


def test_river_network_check_outputs_passes_valid_data(tmp_path):
    river_dir = tmp_path / "data" / "river_network" / "processed"
    river_dir.mkdir(parents=True)
    trenches = pd.DataFrame(
        {
            "trench_id": [1, 2],
            "upstream_node": [1, 2],
            "downstream_node": [2, 3],
            "distance": [1.0, 2.0],
            "system_id": [0, 0],
        }
    )
    trenches.to_parquet(river_dir / "river_network_trenches.parquet", index=False)
    drainage = pd.DataFrame(
        {"trench_id": [1, 2], "drainage_area": [10.0, 20.0], "within_brazil": [True, True]}
    )
    drainage.to_parquet(river_dir / "river_network_drainage_areas.parquet", index=False)
    trench_adm2 = pd.DataFrame({"trench_id": [1, 2], "adm2": ["X", "X"]})
    trench_adm2.to_parquet(river_dir / "river_network_trench_adm2_matches.parquet", index=False)
    dominant_systems = pd.DataFrame({"adm2": ["X"], "system_id": [0]})
    dominant_systems.to_parquet(river_dir / "river_network_adm2_dominant_systems.parquet", index=False)
    otto_basins = pd.DataFrame(
        {"trench_id": [1, 2], **{f"otto_basin_l{level}": ["745539"[:level]] * 2 for level in range(1, 7)}}
    )
    otto_basins.to_parquet(river_dir / "river_network_otto_basins.parquet", index=False)
    adm2_otto_basins = pd.DataFrame(
        {"adm2": ["X"], **{f"otto_basin_l{level}": ["745539"[:level]] for level in range(1, 7)}}
    )
    adm2_otto_basins.to_parquet(river_dir / "river_network_adm2_otto_basins.parquet", index=False)

    adapter = SOURCE_ADAPTERS["river_network"]
    artifacts = adapter.check_outputs(tmp_path)

    assert all(artifact.ok for artifact in artifacts)


def test_river_network_check_fetched_missing_raw_hydrography(tmp_path):
    adapter = SOURCE_ADAPTERS["river_network"]

    artifacts = adapter.check_fetched(tmp_path)

    assert len(artifacts) == 1
    assert not artifacts[0].exists


def test_river_network_check_fetched_valid_gpkg(tmp_path):
    import geopandas as gpd
    from shapely.geometry import Point

    from river_pollution_brazil.data.sources.river_network.constants import (
        DEFAULT_RAW_GPKG_PATH,
        DEFAULT_RAW_GPKG_TRENCHES_LAYER,
    )

    gpkg_path = tmp_path / DEFAULT_RAW_GPKG_PATH
    gpkg_path.parent.mkdir(parents=True, exist_ok=True)
    frame = gpd.GeoDataFrame({"geometry": [Point(0, 0)]}, crs=4326)
    frame.to_file(gpkg_path, layer=DEFAULT_RAW_GPKG_TRENCHES_LAYER, driver="GPKG")

    adapter = SOURCE_ADAPTERS["river_network"]
    artifacts = adapter.check_fetched(tmp_path)

    assert artifacts[0].exists
    assert artifacts[0].ok


# --------------------------------------------------------------------------
# gadm
# --------------------------------------------------------------------------

def test_gadm_list_fetched_absent(tmp_path):
    adapter = SOURCE_ADAPTERS["gadm"]

    listing = adapter.list_fetched(tmp_path)

    assert listing.present == 0
    assert listing.expected == 1


def test_gadm_check_outputs_missing(tmp_path):
    adapter = SOURCE_ADAPTERS["gadm"]

    artifacts = adapter.check_outputs(tmp_path)

    assert len(artifacts) == 1
    assert not artifacts[0].exists


def test_gadm_check_fetched_valid_raw_file_is_ok_but_output_still_missing(tmp_path):
    """check_fetched checks the raw file; check_outputs checks the simplified
    preprocessing output -- gadm's own preprocess step (src/river_pollution_brazil/data/sources/gadm)
    is what produces the latter, so a valid raw file alone doesn't satisfy
    check_outputs."""
    import geopandas as gpd
    from shapely.geometry import Point

    from river_pollution_brazil.data.sources.gadm.constants import DEFAULT_ADM2_LAYER, RAW_GADM_PATH

    gadm_path = tmp_path / RAW_GADM_PATH
    gadm_path.parent.mkdir(parents=True, exist_ok=True)
    frame = gpd.GeoDataFrame({"geometry": [Point(0, 0)]}, crs=4326)
    frame.to_file(gadm_path, layer=DEFAULT_ADM2_LAYER, driver="GPKG")

    adapter = SOURCE_ADAPTERS["gadm"]

    fetched = adapter.check_fetched(tmp_path)
    outputs = adapter.check_outputs(tmp_path)

    assert fetched[0].ok
    assert not outputs[0].exists


def test_gadm_check_outputs_valid_simplified_file_is_ok(tmp_path):
    """check_outputs requires both layers -- ADM_ADM_0 and ADM_ADM_2 -- to be
    present and readable in the simplified output, since gadm preprocess()
    writes both."""
    import geopandas as gpd
    from shapely.geometry import Point

    from river_pollution_brazil.data.sources.gadm.constants import (
        DEFAULT_ADM0_LAYER,
        DEFAULT_ADM2_LAYER,
        DEFAULT_SIMPLIFIED_GADM_PATH,
    )

    gadm_path = tmp_path / DEFAULT_SIMPLIFIED_GADM_PATH
    gadm_path.parent.mkdir(parents=True, exist_ok=True)
    frame = gpd.GeoDataFrame({"geometry": [Point(0, 0)]}, crs=4326)
    frame.to_file(gadm_path, layer=DEFAULT_ADM0_LAYER, driver="GPKG")
    frame.to_file(gadm_path, layer=DEFAULT_ADM2_LAYER, driver="GPKG")

    adapter = SOURCE_ADAPTERS["gadm"]

    outputs = adapter.check_outputs(tmp_path)

    assert outputs[0].ok


# --------------------------------------------------------------------------
# land_cover
# --------------------------------------------------------------------------

def test_land_cover_list_fetched_no_raw_dir(tmp_path):
    adapter = SOURCE_ADAPTERS["land_cover"]

    listing = adapter.list_fetched(tmp_path)

    assert listing.present == 0
    assert listing.expected == 40  # 1985..2024 inclusive


def test_land_cover_list_fetched_detects_year_gap(tmp_path):
    datadir = tmp_path / "data" / "land_cover" / "raw" / "lc_mapbiomas10_30"
    datadir.mkdir(parents=True)
    for year in (2000, 2001, 2003):
        (datadir / f"brazil_coverage_{year}.tif").write_bytes(b"fake-tif")

    adapter = SOURCE_ADAPTERS["land_cover"]
    listing = adapter.list_fetched(tmp_path)

    assert listing.present == 3
    assert listing.expected == 40  # deterministic 1985..2024 span, not observed span
    assert "2002" in listing.detail


def test_land_cover_check_outputs_missing(tmp_path):
    adapter = SOURCE_ADAPTERS["land_cover"]

    artifacts = adapter.check_outputs(tmp_path)

    assert [artifact.label for artifact in artifacts] == [
        "land_cover_sensor_upstream",
        "land_cover_adm2_upstream",
        "land_cover_mining",
        "land_cover_mining_adm2_upstream",
    ]
    assert all(not artifact.exists for artifact in artifacts)


def _mining_extract(gold_active=3, gold_reveg=1):
    """One trench-year of the C11 extract: 100 pixels, 6 mined (4 garimpo gold, 2 industrial other)."""
    row = {"trench_id": 1, "year": 2020, "land_cover_total": 100, "land_cover_class_0": 94}
    for group in range(1, 6):
        row[f"land_cover_class_{group}"] = 0
        row[f"land_cover_class_{group}1"] = 0
        row[f"land_cover_class_{group}2"] = 0
    row.update(land_cover_class_1=4, land_cover_class_11=gold_active, land_cover_class_12=gold_reveg)
    row.update(land_cover_class_5=2, land_cover_class_51=2)
    return pd.DataFrame([row])


def _mining_adm2(total=100.0):
    counts = {-1: total, 0: 94.0, 1: 4.0, 11: 3.0, 12: 1.0, 5: 2.0, 51: 2.0}
    rows = []
    for class_id in (-1, 0, 1, 2, 3, 4, 5, 11, 12, 21, 22, 31, 32, 41, 42, 51, 52):
        cnt = counts.get(class_id, 0.0)
        rows.append({"mun_id": "150553", "year": 2020, "bucket": 0, "land_cover_class": class_id,
                     "n": 3, "cnt": cnt, "share": cnt / total, "bucket_intersects_adm2": False})
    return pd.DataFrame(rows)


def _write_mining_outputs(root, extract, adm2):
    extract_path = root / "data" / "land_cover" / "processed" / "extract" / "land_cover_mining.parquet"
    adm2_path = root / "data" / "land_cover" / "processed" / "aggregate" / "land_cover_mining_adm2_upstream.parquet"
    for path, frame in ((extract_path, extract), (adm2_path, adm2)):
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_parquet(path, index=False)


def _mining_artifacts(root):
    artifacts = SOURCE_ADAPTERS["land_cover"].check_outputs(root)
    return {artifact.label: artifact for artifact in artifacts if "mining" in artifact.label}


def test_land_cover_mining_outputs_pass_when_groups_and_phases_add_up(tmp_path):
    _write_mining_outputs(tmp_path, _mining_extract(), _mining_adm2())

    artifacts = _mining_artifacts(tmp_path)

    assert all(artifact.exists and artifact.ok for artifact in artifacts.values())


def test_land_cover_mining_extract_flags_phases_that_do_not_add_up(tmp_path):
    _write_mining_outputs(tmp_path, _mining_extract(gold_reveg=2), _mining_adm2())

    checks = {check.name: check for check in _mining_artifacts(tmp_path)["land_cover_mining"].checks}

    assert checks["groups_add_up"].ok
    assert not checks["phases_add_up"].ok


def test_land_cover_mining_adm2_flags_groups_that_do_not_add_up_and_shares_above_one(tmp_path):
    _write_mining_outputs(tmp_path, _mining_extract(), _mining_adm2(total=90.0))

    checks = {check.name: check for check in _mining_artifacts(tmp_path)["land_cover_mining_adm2_upstream"].checks}

    assert not checks["groups_add_up"].ok
    assert not checks["value_range:share"].ok
    assert checks["phases_add_up"].ok


def test_land_cover_check_outputs_flags_out_of_range_share(tmp_path):
    """The real output is long-format (land_cover_class as a row value, a
    single "share" column), not per-class "{class}_shr" columns."""
    output_dir = tmp_path / "data" / "land_cover" / "processed" / "aggregate"
    output_dir.mkdir(parents=True)
    frame = pd.DataFrame(
        {
            "station_code": ["A"],
            "year": [2020],
            "land_cover_class": ["forest"],
            "share": [1.5],
        }
    )
    frame.to_parquet(output_dir / "land_cover_sensor_upstream.parquet", index=False)

    adapter = SOURCE_ADAPTERS["land_cover"]
    artifacts = adapter.check_outputs(tmp_path)

    assert artifacts[0].exists
    assert not artifacts[0].ok


def test_land_cover_check_outputs_tracks_adm2_upstream(tmp_path):
    """land_cover_adm2_upstream.parquet -- the ADM2/river roll-up produced by
    aggregate_along_rivers() -- must be tracked like the other aggregate-stage
    outputs, not silently ignored."""
    output_dir = tmp_path / "data" / "land_cover" / "processed" / "aggregate"
    output_dir.mkdir(parents=True)
    frame = pd.DataFrame(
        {
            "mun_id": ["350001"],
            "year": [2020],
            "land_cover_class": ["forest"],
            "share": [0.5],
        }
    )
    frame.to_parquet(output_dir / "land_cover_adm2_upstream.parquet", index=False)

    adapter = SOURCE_ADAPTERS["land_cover"]
    artifacts = adapter.check_outputs(tmp_path)

    adm2_upstream = next(a for a in artifacts if a.label == "land_cover_adm2_upstream")
    assert adm2_upstream.exists
    assert adm2_upstream.ok


def test_land_cover_check_fetched_missing(tmp_path):
    adapter = SOURCE_ADAPTERS["land_cover"]

    artifacts = adapter.check_fetched(tmp_path)

    assert len(artifacts) == 1
    assert not artifacts[0].exists


def test_land_cover_check_fetched_existing_empty_raw_dir_reports_absent(tmp_path):
    """The raw datadir can exist on disk with zero matching tiles inside --
    exists must reflect that no tile was actually found, not merely that the
    directory happens to be present."""
    datadir = tmp_path / "data" / "land_cover" / "raw" / "lc_mapbiomas10_30"
    datadir.mkdir(parents=True)

    adapter = SOURCE_ADAPTERS["land_cover"]
    artifacts = adapter.check_fetched(tmp_path)

    assert len(artifacts) == 1
    assert not artifacts[0].exists


def _write_fake_tile(path, *, valid: bool):
    if not valid:
        path.write_bytes(b"not-a-real-tif")
        return
    import numpy as np
    import rasterio
    from rasterio.transform import from_origin

    transform = from_origin(-45.0, -10.0, 0.001, 0.001)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=1,
        width=1,
        count=1,
        dtype="uint8",
        crs="EPSG:4326",
        transform=transform,
    ) as dataset:
        dataset.write(np.array([[1]], dtype="uint8"), 1)


def test_land_cover_check_fetched_valid_tile(tmp_path):
    datadir = tmp_path / "data" / "land_cover" / "raw" / "lc_mapbiomas10_30"
    datadir.mkdir(parents=True)
    _write_fake_tile(datadir / "brazil_coverage_2020.tif", valid=True)

    adapter = SOURCE_ADAPTERS["land_cover"]
    artifacts = adapter.check_fetched(tmp_path)

    assert artifacts[0].exists
    assert artifacts[0].ok


def test_land_cover_check_fetched_flags_corrupt_tile(tmp_path):
    datadir = tmp_path / "data" / "land_cover" / "raw" / "lc_mapbiomas10_30"
    datadir.mkdir(parents=True)
    _write_fake_tile(datadir / "brazil_coverage_2020.tif", valid=False)

    adapter = SOURCE_ADAPTERS["land_cover"]
    artifacts = adapter.check_fetched(tmp_path)

    assert artifacts[0].exists
    assert not artifacts[0].ok


def test_land_cover_check_fetched_caches_unchanged_tiles(tmp_path):
    """The (size, mtime_ns)-keyed cache must skip re-checking a tile whose
    file hasn't changed since the last run."""
    from river_pollution_brazil.data.verification import checks as checks_module

    datadir = tmp_path / "data" / "land_cover" / "raw" / "lc_mapbiomas10_30"
    datadir.mkdir(parents=True)
    _write_fake_tile(datadir / "brazil_coverage_2020.tif", valid=True)

    adapter = SOURCE_ADAPTERS["land_cover"]
    adapter.check_fetched(tmp_path)  # first run populates the cache

    call_count = 0
    original = checks_module.check_raster_header_readable

    def counting_check(path, **kwargs):
        nonlocal call_count
        call_count += 1
        return original(path, **kwargs)

    import river_pollution_brazil.data.verification.sources as sources_module

    sources_module.check_raster_header_readable = counting_check
    try:
        adapter.check_fetched(tmp_path)  # unchanged file -> cache hit, no re-check
    finally:
        sources_module.check_raster_header_readable = original

    assert call_count == 0


# --------------------------------------------------------------------------
# sensor_data
# --------------------------------------------------------------------------

def test_sensor_data_list_fetched_counts_raw_export_parquets(tmp_path):
    from river_pollution_brazil.data.sources.sensor_data.constants import get_raw_dir
    from river_pollution_brazil.data.sources.sensor_data.schema import RAW_STATIONS_PARQUET

    adapter = SOURCE_ADAPTERS["sensor_data"]

    listing = adapter.list_fetched(tmp_path)
    assert listing.present == 0
    assert listing.expected == 3

    raw = get_raw_dir(tmp_path)
    raw.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"station_code": ["1"]}).to_parquet(raw / RAW_STATIONS_PARQUET, index=False)

    listing = adapter.list_fetched(tmp_path)
    assert listing.present == 1
    assert listing.expected == 3


def test_sensor_data_check_outputs_recognizes_columns_kept_as_named_index(tmp_path):
    """The real assembled panel is written with station_code/datetime as a
    named index (`.set_index([...]).to_parquet(..., index=True)`), not plain
    columns. `check_required_columns` only sees `frame.columns`, so those
    index levels must be restored or they're falsely reported as missing."""
    output_dir = tmp_path / "data" / "sensor_data" / "processed" / "aggregate"
    output_dir.mkdir(parents=True)
    frame = pd.DataFrame(
        {
            "station_code": ["S1"],
            "datetime": pd.to_datetime(["2020-01-01"]),
            "discharge": [10.0],
        }
    ).set_index(["station_code", "datetime"])
    frame.to_parquet(output_dir / ASSEMBLED_SENSOR_DATA_PARQUET, index=True)

    adapter = SOURCE_ADAPTERS["sensor_data"]
    artifacts = adapter.check_outputs(tmp_path)

    required_columns_check = next(c for c in artifacts[0].checks if c.name == "required_columns")
    assert required_columns_check.ok, required_columns_check.message


def test_sensor_data_check_outputs_flags_discharge_out_of_range(tmp_path):
    """The final assembled table renames "discharge" to
    "streamflow_discharge_day"; the plain "discharge" column never survives
    to this output, so the range check must target the renamed column."""
    output_dir = tmp_path / "data" / "sensor_data" / "processed" / "aggregate"
    output_dir.mkdir(parents=True)
    frame = pd.DataFrame(
        {
            "station_code": ["S1"],
            "datetime": pd.to_datetime(["2020-01-01"]),
            "streamflow_discharge_day": [2_000_000.0],
        }
    )
    frame.to_parquet(output_dir / ASSEMBLED_SENSOR_DATA_PARQUET, index=False)

    adapter = SOURCE_ADAPTERS["sensor_data"]
    artifacts = adapter.check_outputs(tmp_path)

    assert artifacts[0].exists
    assert not artifacts[0].ok


def test_sensor_data_check_fetched_missing(tmp_path):
    adapter = SOURCE_ADAPTERS["sensor_data"]

    artifacts = adapter.check_fetched(tmp_path)

    # station_inventory + raw_water_quality + raw_streamflow, all absent; the
    # archives dir doesn't exist so no raw_archives artifact is emitted.
    assert {a.label for a in artifacts} == {"station_inventory", "raw_water_quality", "raw_streamflow"}
    assert all(not artifact.exists for artifact in artifacts)


def test_sensor_data_check_fetched_unreadable_stations_parquet_reports_failed_not_crashed(tmp_path):
    """A stations parquet that exists but isn't a valid GeoParquet (truncated,
    or written by an older export without geometry) must surface as a failed
    check, not propagate an exception and crash verification -- see the module
    docstring's "must degrade gracefully... never raised" contract."""
    from river_pollution_brazil.data.sources.sensor_data.constants import get_raw_dir
    from river_pollution_brazil.data.sources.sensor_data.schema import RAW_STATIONS_PARQUET

    raw = get_raw_dir(tmp_path)
    raw.mkdir(parents=True, exist_ok=True)
    # A plain (non-geo) parquet: readable by pandas, but gpd.read_parquet raises.
    pd.DataFrame({"station_code": ["1"]}).to_parquet(raw / RAW_STATIONS_PARQUET, index=False)

    adapter = SOURCE_ADAPTERS["sensor_data"]
    artifacts = adapter.check_fetched(tmp_path)

    station_artifact = next(a for a in artifacts if a.label == "station_inventory")
    assert station_artifact.exists
    assert not station_artifact.ok


def test_sensor_data_check_fetched_empty_raw_dir_reports_absent(tmp_path):
    """archives_dir can exist on disk (created but holding zero .zip archives) --
    exists must reflect that no archive was actually found."""
    from river_pollution_brazil.data.sources.sensor_data.constants import get_archives_dir

    archives_dir = get_archives_dir(tmp_path)
    archives_dir.mkdir(parents=True, exist_ok=True)
    (archives_dir / "not-an-archive.txt").write_text("stray file")

    adapter = SOURCE_ADAPTERS["sensor_data"]
    artifacts = adapter.check_fetched(tmp_path)

    archive_artifact = next(a for a in artifacts if a.label == "raw_archives")
    assert not archive_artifact.exists
    assert archive_artifact.checks == []


def test_sensor_data_check_fetched_valid_raw_exports_and_archive(tmp_path):
    import zipfile

    import geopandas as gpd

    from river_pollution_brazil.data.sources.sensor_data.constants import (
        get_archives_dir,
        get_raw_dir,
    )
    from river_pollution_brazil.data.sources.sensor_data.schema import (
        RAW_STATIONS_PARQUET,
        RAW_STREAMFLOW_PARQUET,
        RAW_WATER_QUALITY_PARQUET,
    )

    raw = get_raw_dir(tmp_path)
    raw.mkdir(parents=True, exist_ok=True)
    stations_geo = gpd.GeoDataFrame(
        {"Codigo": ["11111111"]},
        geometry=gpd.points_from_xy([-45.0], [-10.0]),
        crs=4326,
    )
    stations_geo.to_parquet(raw / RAW_STATIONS_PARQUET, index=False)
    pd.DataFrame({"station_code": ["11111111"], "ph": [7.0]}).to_parquet(
        raw / RAW_WATER_QUALITY_PARQUET, index=False
    )
    pd.DataFrame({"station_code": ["11111111"], "discharge_1": [1.0]}).to_parquet(
        raw / RAW_STREAMFLOW_PARQUET, index=False
    )

    archives_dir = get_archives_dir(tmp_path)
    archives_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archives_dir / "11111111.zip", "w") as archive:
        archive.writestr("data.txt", "hello")

    adapter = SOURCE_ADAPTERS["sensor_data"]
    artifacts = adapter.check_fetched(tmp_path)

    assert {a.label for a in artifacts} == {
        "station_inventory",
        "raw_water_quality",
        "raw_streamflow",
        "raw_archives",
    }
    assert all(artifact.exists for artifact in artifacts)
    assert all(artifact.ok for artifact in artifacts)


def test_sensor_data_check_fetched_flags_corrupt_archive(tmp_path):
    from river_pollution_brazil.data.sources.sensor_data.constants import get_archives_dir

    archives_dir = get_archives_dir(tmp_path)
    archives_dir.mkdir(parents=True, exist_ok=True)
    (archives_dir / "corrupt.zip").write_bytes(b"not-a-zip")

    adapter = SOURCE_ADAPTERS["sensor_data"]
    artifacts = adapter.check_fetched(tmp_path)

    archive_artifact = next(a for a in artifacts if a.label == "raw_archives")
    assert archive_artifact.exists
    assert not archive_artifact.ok


# --------------------------------------------------------------------------
# climate
# --------------------------------------------------------------------------

def test_climate_list_fetched_absent_directory_does_not_raise(tmp_path):
    adapter = SOURCE_ADAPTERS["climate"]

    listing = adapter.list_fetched(tmp_path)

    assert listing.present == 0
    assert listing.expected is not None and listing.expected > 0


def test_climate_list_fetched_counts_zarr_store_variables_not_raw_files(tmp_path):
    """era5_land_hourly, era5_land_daily, and era5_land_arco all write into
    the same shared zarr store, and preprocessing deletes each raw .grib
    once it's folded in -- fetch completeness must be read from which
    variable arrays exist in that store, not from raw-file/manifest
    presence per fetch variant."""
    from river_pollution_brazil.data.sources.climate.constants import DEFAULT_ERA5_LAND_STORE_PATH

    adapter = SOURCE_ADAPTERS["climate"]
    store_path = tmp_path / DEFAULT_ERA5_LAND_STORE_PATH
    for variable in ("tp", "sro", "2t"):
        (store_path / variable).mkdir(parents=True)
    # A coordinate array, not a data variable -- must not be counted.
    (store_path / "latitude").mkdir(parents=True)

    listing = adapter.list_fetched(tmp_path)

    assert listing.present == 3
    assert listing.expected is not None and listing.expected > 3


def test_climate_check_outputs_missing(tmp_path):
    adapter = SOURCE_ADAPTERS["climate"]

    artifacts = adapter.check_outputs(tmp_path)

    assert len(artifacts) == 2
    assert all(not artifact.exists for artifact in artifacts)


def test_climate_check_outputs_flags_out_of_range_value(tmp_path):
    """Both climate outputs are long-format: the variable code lives as a
    row value in "climate_variable", not baked into the column name, so the
    range check must filter by that column rather than match a column-name
    prefix (which would never match anything in this schema)."""
    output_dir = tmp_path / "data" / "climate" / "processed" / "aggregate"
    output_dir.mkdir(parents=True)
    frame = pd.DataFrame(
        {
            "station_code": ["S1"],
            "date": pd.to_datetime(["2020-01-01"]),
            "distance_bucket": ["0"],
            "climate_variable": ["2t"],
            "reachable_trench_count": [1],
            "mean_day": [1000.0],  # far outside the (180, 340) Kelvin range
        }
    )
    frame.to_parquet(output_dir / "climate_sensor_upstream.parquet", index=False)

    adapter = SOURCE_ADAPTERS["climate"]
    artifacts = adapter.check_outputs(tmp_path)

    sensor_artifact = next(a for a in artifacts if a.label == "climate_sensor_upstream")
    assert sensor_artifact.exists
    assert not sensor_artifact.ok


def test_climate_check_fetched_missing_store(tmp_path):
    adapter = SOURCE_ADAPTERS["climate"]

    artifacts = adapter.check_fetched(tmp_path)

    assert len(artifacts) == 1
    assert not artifacts[0].exists


def test_climate_check_fetched_flags_out_of_range_value(tmp_path):
    import numpy as np
    import xarray as xr

    from river_pollution_brazil.data.sources.climate.constants import DEFAULT_ERA5_LAND_STORE_PATH

    store_path = tmp_path / DEFAULT_ERA5_LAND_STORE_PATH
    time = pd.date_range("2020-01-01", periods=3, freq="D")
    dataset = xr.Dataset(
        {"2t": (("time", "latitude", "longitude"), np.full((3, 1, 1), 50.0))},  # far outside [180, 340] K
        coords={"time": time, "latitude": [-10.0], "longitude": [-45.0]},
    )
    dataset.to_zarr(store_path, mode="w", consolidated=False)

    adapter = SOURCE_ADAPTERS["climate"]
    artifacts = adapter.check_fetched(tmp_path)

    assert artifacts[0].exists
    assert not artifacts[0].ok


def test_climate_check_fetched_applies_stored_unit_conversion(tmp_path):
    """`ERA5L_VALUE_RANGES` is in raw GRIB units (Kelvin, metres) but the shared
    store is written unit-converted (degC, mm/day). The check must re-apply each
    array's recorded ``scale_factor_applied`` / ``offset_applied`` to the range,
    and tolerate the sub-epsilon float noise the conversion leaves behind."""
    import numpy as np
    import xarray as xr

    from river_pollution_brazil.data.sources.climate.constants import DEFAULT_ERA5_LAND_STORE_PATH

    store_path = tmp_path / DEFAULT_ERA5_LAND_STORE_PATH
    time = pd.date_range("2020-01-01", periods=3, freq="D")
    coords = {"time": time, "latitude": [-10.0], "longitude": [-45.0]}
    dataset = xr.Dataset(
        {
            # 25 degC -- fine, but far outside the raw [180, 340] K range
            "2t": (("time", "latitude", "longitude"), np.full((3, 1, 1), 25.0)),
            # realistic soil moisture with a negative rounding artifact at zero
            "swvl1": (("time", "latitude", "longitude"), np.full((3, 1, 1), -1.3e-20)),
        },
        coords=coords,
    )
    dataset["2t"].attrs.update(scale_factor_applied=1.0, offset_applied=-273.15, units="degC")
    dataset["swvl1"].attrs.update(scale_factor_applied=1.0, offset_applied=0.0, units="m3 m-3")
    dataset.to_zarr(store_path, mode="w", consolidated=False)

    adapter = SOURCE_ADAPTERS["climate"]
    artifacts = adapter.check_fetched(tmp_path)

    by_name = {c.name: c for c in artifacts[0].checks}
    assert by_name["value_range:2t"].ok
    assert by_name["value_range:swvl1"].ok


# --------------------------------------------------------------------------
# biomes
# --------------------------------------------------------------------------

def test_biomes_list_fetched_absent(tmp_path):
    adapter = SOURCE_ADAPTERS["biomes"]

    listing = adapter.list_fetched(tmp_path)

    assert listing.present == 0
    assert listing.expected == 1


def test_biomes_check_outputs_missing_required_column(tmp_path):
    output_dir = tmp_path / "data" / "biomes" / "processed"
    output_dir.mkdir(parents=True)
    frame = pd.DataFrame({"mun_id": ["350001"]})  # missing "biome"
    frame.to_parquet(output_dir / "biomes_adm2.parquet", index=False)

    adapter = SOURCE_ADAPTERS["biomes"]
    artifacts = adapter.check_outputs(tmp_path)

    adm2_artifact = next(a for a in artifacts if a.label == "biome_adm2")
    assert adm2_artifact.exists
    assert not adm2_artifact.ok


def test_biomes_check_fetched_missing(tmp_path):
    adapter = SOURCE_ADAPTERS["biomes"]

    artifacts = adapter.check_fetched(tmp_path)

    assert len(artifacts) == 1
    assert not artifacts[0].exists


def test_biomes_check_fetched_valid_archive(tmp_path):
    import zipfile

    from river_pollution_brazil.data.sources.biomes.constants import archive_path

    path = archive_path(tmp_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("biomes.shp", "fake-shapefile-bytes" * 100)

    adapter = SOURCE_ADAPTERS["biomes"]
    artifacts = adapter.check_fetched(tmp_path)

    assert artifacts[0].exists
    assert artifacts[0].ok


def test_biomes_check_fetched_flags_corrupt_archive(tmp_path):
    from river_pollution_brazil.data.sources.biomes.constants import archive_path

    path = archive_path(tmp_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"not-a-zip" * 200)

    adapter = SOURCE_ADAPTERS["biomes"]
    artifacts = adapter.check_fetched(tmp_path)

    assert artifacts[0].exists
    assert not artifacts[0].ok


# --------------------------------------------------------------------------
# population
# --------------------------------------------------------------------------

def test_population_list_fetched_absent(tmp_path):
    adapter = SOURCE_ADAPTERS["population"]

    listing = adapter.list_fetched(tmp_path)

    assert listing.present == 0
    assert listing.expected == 1


def test_population_check_outputs_valid(tmp_path):
    output_dir = tmp_path / "data" / "population" / "processed"
    output_dir.mkdir(parents=True)
    frame = pd.DataFrame(
        {
            "mun_id": ["350001"],
            "year": [2020],
            "sex": ["M"],
            "age_group": ["0-4"],
            "population": [100],
        }
    )
    frame.to_parquet(output_dir / "population.parquet", index=False)

    adapter = SOURCE_ADAPTERS["population"]
    artifacts = adapter.check_outputs(tmp_path)

    assert artifacts[0].exists
    assert artifacts[0].ok


def test_population_check_fetched_missing(tmp_path):
    adapter = SOURCE_ADAPTERS["population"]

    artifacts = adapter.check_fetched(tmp_path)

    assert len(artifacts) == 1
    assert not artifacts[0].exists


def test_population_check_fetched_valid_raw_columns(tmp_path):
    """The raw parquet keeps the BigQuery query's original (Portuguese)
    column names -- these are renamed only during preprocessing, so
    check_fetched must check the raw names, not the final output's."""
    from river_pollution_brazil.data.sources.population.constants import (
        raw_dir as _population_raw_dir,
    )

    raw_dir = _population_raw_dir(tmp_path)
    raw_dir.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(
        {
            "ano": [2020],
            "id_municipio": ["350001"],
            "id_municipio_nome": ["Sao Paulo"],
            "sexo": ["M"],
            "grupo_idade": ["0-4"],
            "populacao": [100],
        }
    )
    frame.to_parquet(raw_dir / "population_raw.parquet", index=False)

    adapter = SOURCE_ADAPTERS["population"]
    artifacts = adapter.check_fetched(tmp_path)

    assert artifacts[0].exists
    assert artifacts[0].ok


def test_population_check_fetched_flags_negative_populacao(tmp_path):
    from river_pollution_brazil.data.sources.population.constants import (
        raw_dir as _population_raw_dir,
    )

    raw_dir = _population_raw_dir(tmp_path)
    raw_dir.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(
        {
            "ano": [2020],
            "id_municipio": ["350001"],
            "id_municipio_nome": ["Sao Paulo"],
            "sexo": ["M"],
            "grupo_idade": ["0-4"],
            "populacao": [-1],
        }
    )
    frame.to_parquet(raw_dir / "population_raw.parquet", index=False)

    adapter = SOURCE_ADAPTERS["population"]
    artifacts = adapter.check_fetched(tmp_path)

    assert artifacts[0].exists
    assert not artifacts[0].ok


# --------------------------------------------------------------------------
# health
# --------------------------------------------------------------------------

def test_health_list_fetched_no_manifests(tmp_path):
    adapter = SOURCE_ADAPTERS["health"]

    listing = adapter.list_fetched(tmp_path)

    assert listing.present == 0
    assert listing.expected is None


def test_health_list_fetched_counts_completed_batches(tmp_path):
    manifest_dir = tmp_path / "data" / "health" / "raw" / "SIH_RESIDENCE_TOTAL_MUNICIPALITY_YEAR"
    manifest_dir.mkdir(parents=True)
    entries = [
        {"batch_id": "2020", "status": "completed", "raw_path": "x.csv"},
        {"batch_id": "2021", "status": "pending", "raw_path": "y.csv"},
    ]
    with open(manifest_dir / "manifest.jsonl", "w") as handle:
        for entry in entries:
            handle.write(json.dumps(entry) + "\n")

    adapter = SOURCE_ADAPTERS["health"]
    listing = adapter.list_fetched(tmp_path)

    assert listing.present == 1
    assert listing.expected == 2


def test_health_check_outputs_all_missing(tmp_path):
    adapter = SOURCE_ADAPTERS["health"]

    artifacts = adapter.check_outputs(tmp_path)

    # Three SIH tables, five birth-outcome tables, the births summary, mortality and infant deaths.
    assert len(artifacts) == 11
    assert all(not artifact.exists for artifact in artifacts)


def test_health_check_outputs_flags_negative_metric_value(tmp_path):
    output_dir = tmp_path / "data" / "health" / "processed"
    output_dir.mkdir(parents=True)
    frame = pd.DataFrame(
        {
            "municipality_code": ["350001"],
            "year": [2020],
            "metric_name": ["total_requests"],
            "metric_value": [-5.0],
        }
    )
    frame.to_parquet(output_dir / "health_hospitalizations.parquet", index=False)

    adapter = SOURCE_ADAPTERS["health"]
    artifacts = adapter.check_outputs(tmp_path)

    artifact = next(a for a in artifacts if a.label == "health_hospitalizations.parquet")
    assert artifact.exists
    assert not artifact.ok


def test_health_check_outputs_flags_negative_birth_outcome_total(tmp_path):
    output_dir = tmp_path / "data" / "health" / "processed"
    output_dir.mkdir(parents=True)
    frame = pd.DataFrame({"mun_id": ["350001"], "year": [2020], "Total": [-1.0]})
    frame.to_parquet(output_dir / "health_birth_weight.parquet", index=False)

    adapter = SOURCE_ADAPTERS["health"]
    artifacts = adapter.check_outputs(tmp_path)

    artifact = next(a for a in artifacts if a.label == "health_birth_weight.parquet")
    assert artifact.exists
    assert not artifact.ok


def test_health_check_outputs_flags_negative_death_count(tmp_path):
    output_dir = tmp_path / "data" / "health" / "processed"
    output_dir.mkdir(parents=True)
    frame = pd.DataFrame(
        {"mun_id": ["350001"], "year": [2020], "source_system": ["sim_icd10"], "deaths_total": [-1.0], "deaths_under_1": [0.0]}
    )
    frame.to_parquet(output_dir / "health_mortality.parquet", index=False)

    adapter = SOURCE_ADAPTERS["health"]
    artifacts = adapter.check_outputs(tmp_path)

    artifact = next(a for a in artifacts if a.label == "health_mortality.parquet")
    assert artifact.exists
    assert not artifact.ok


def test_health_check_fetched_no_completed_batches(tmp_path):
    adapter = SOURCE_ADAPTERS["health"]

    artifacts = adapter.check_fetched(tmp_path)

    assert len(artifacts) == 3
    assert all(not artifact.exists for artifact in artifacts)


def test_health_check_fetched_existing_raw_dir_with_no_completed_batch_reports_absent(tmp_path):
    """The raw batch DIRECTORY can exist (e.g. holding only pending/failed
    attempts) even when there's no genuinely completed, on-disk batch --
    `exists` must reflect that there's no usable data, not merely that the
    directory happens to be present on disk (which would otherwise report
    exists=True with zero checks, unfalsifiable and indistinguishable from a
    real "verified" result)."""
    table_name = "SIH_RESIDENCE_TOTAL_MUNICIPALITY_YEAR"
    manifest_dir = tmp_path / "data" / "health" / "raw" / table_name
    manifest_dir.mkdir(parents=True)
    entries = [{"batch_id": "2020", "status": "pending", "raw_path": str(manifest_dir / "batch_2020.csv")}]
    with open(manifest_dir / "manifest.jsonl", "w") as handle:
        for entry in entries:
            handle.write(json.dumps(entry) + "\n")

    adapter = SOURCE_ADAPTERS["health"]
    artifacts = adapter.check_fetched(tmp_path)

    artifact = next(a for a in artifacts if a.label == f"health_batches:{table_name}")
    assert not artifact.exists
    assert artifact.checks == []


def _write_health_batch(tmp_path, table_name, *, valid: bool):
    manifest_dir = tmp_path / "data" / "health" / "raw" / table_name
    manifest_dir.mkdir(parents=True, exist_ok=True)
    csv_path = manifest_dir / "batch_2020.csv"
    if valid:
        csv_path.write_text(
            '"Município";"Valor"\n"110001 Alta Floresta D\'Oeste";"10"\n',
            encoding="latin1",
        )
    else:
        csv_path.write_text("not,a,datasus,csv\n", encoding="latin1")
    entries = [{"batch_id": "2020", "status": "completed", "raw_path": str(csv_path)}]
    with open(manifest_dir / "manifest.jsonl", "w") as handle:
        for entry in entries:
            handle.write(json.dumps(entry) + "\n")


def test_health_check_fetched_valid_csv_sample(tmp_path):
    table_name = "SIH_RESIDENCE_TOTAL_MUNICIPALITY_YEAR"
    _write_health_batch(tmp_path, table_name, valid=True)

    adapter = SOURCE_ADAPTERS["health"]
    artifacts = adapter.check_fetched(tmp_path)

    artifact = next(a for a in artifacts if a.label == f"health_batches:{table_name}")
    assert artifact.exists
    assert artifact.ok


def test_health_check_fetched_flags_unparseable_csv(tmp_path):
    table_name = "SIH_RESIDENCE_TOTAL_MUNICIPALITY_YEAR"
    _write_health_batch(tmp_path, table_name, valid=False)

    adapter = SOURCE_ADAPTERS["health"]
    artifacts = adapter.check_fetched(tmp_path)

    artifact = next(a for a in artifacts if a.label == f"health_batches:{table_name}")
    assert artifact.exists
    assert not artifact.ok


# --------------------------------------------------------------------------
# assembly
# --------------------------------------------------------------------------

ASSEMBLY_CONFIG_YAML = """
datasets:
  - id: sensor_panel
    mode: sensor
    index: [station_code, datetime]
    output_path: data/assembly/sensor_panel.parquet
    sources:
      - name: water_quality
        path: data/sensor_data/processed/aggregate/sensor_data.parquet
        join_keys: [station_code, datetime]
        variables: [ph, turbidity]
"""


def test_assembly_list_fetched_missing_config(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "river_pollution_brazil.data.assembly.constants.DEFAULT_CONFIG_PATH", str(tmp_path / "missing.yaml")
    )
    adapter = SOURCE_ADAPTERS["assembly"]

    listing = adapter.list_fetched(tmp_path)

    assert listing.present == 0
    assert listing.expected is None


def test_assembly_check_outputs_missing_required_column(tmp_path, monkeypatch):
    config_path = tmp_path / "assembly_datasets.yaml"
    config_path.write_text(ASSEMBLY_CONFIG_YAML)
    monkeypatch.setattr(
        "river_pollution_brazil.data.assembly.constants.DEFAULT_CONFIG_PATH", str(config_path)
    )

    output_dir = tmp_path / "data" / "assembly"
    output_dir.mkdir(parents=True)
    # Missing the declared "turbidity" column.
    frame = pd.DataFrame({"station_code": ["S1"], "datetime": pd.to_datetime(["2020-01-01"]), "ph": [7.0]})
    frame.to_parquet(output_dir / "sensor_panel.parquet", index=False)

    adapter = SOURCE_ADAPTERS["assembly"]
    artifacts = adapter.check_outputs(tmp_path)

    assert len(artifacts) == 1
    assert artifacts[0].exists
    assert not artifacts[0].ok


def test_assembly_check_outputs_passes_when_columns_present(tmp_path, monkeypatch):
    config_path = tmp_path / "assembly_datasets.yaml"
    config_path.write_text(ASSEMBLY_CONFIG_YAML)
    monkeypatch.setattr(
        "river_pollution_brazil.data.assembly.constants.DEFAULT_CONFIG_PATH", str(config_path)
    )

    output_dir = tmp_path / "data" / "assembly"
    output_dir.mkdir(parents=True)
    frame = pd.DataFrame(
        {
            "station_code": ["S1"],
            "datetime": pd.to_datetime(["2020-01-01"]),
            "ph": [7.0],
            "turbidity": [2.0],
        }
    )
    frame.to_parquet(output_dir / "sensor_panel.parquet", index=False)

    adapter = SOURCE_ADAPTERS["assembly"]
    artifacts = adapter.check_outputs(tmp_path)

    assert artifacts[0].ok


def test_assembly_check_outputs_tolerates_sparse_but_not_all_null_column(tmp_path, monkeypatch):
    config_path = tmp_path / "assembly_datasets.yaml"
    config_path.write_text(ASSEMBLY_CONFIG_YAML)
    monkeypatch.setattr(
        "river_pollution_brazil.data.assembly.constants.DEFAULT_CONFIG_PATH", str(config_path)
    )

    output_dir = tmp_path / "data" / "assembly"
    output_dir.mkdir(parents=True)
    # "turbidity" is present for only 1 of 100 rows -- legitimate sparsity for
    # a rarely-tested analyte should not fail the check on its own.
    frame = pd.DataFrame(
        {
            "station_code": [f"S{i}" for i in range(100)],
            "datetime": pd.to_datetime(["2020-01-01"] * 100),
            "ph": [7.0] * 100,
            "turbidity": [2.0] + [None] * 99,
        }
    )
    frame.to_parquet(output_dir / "sensor_panel.parquet", index=False)

    adapter = SOURCE_ADAPTERS["assembly"]
    artifacts = adapter.check_outputs(tmp_path)

    assert artifacts[0].ok
    assert all(check.ok for check in artifacts[0].checks if check.name.startswith("has_data:"))


def test_assembly_check_outputs_fails_entirely_null_column(tmp_path, monkeypatch):
    config_path = tmp_path / "assembly_datasets.yaml"
    config_path.write_text(ASSEMBLY_CONFIG_YAML)
    monkeypatch.setattr(
        "river_pollution_brazil.data.assembly.constants.DEFAULT_CONFIG_PATH", str(config_path)
    )

    output_dir = tmp_path / "data" / "assembly"
    output_dir.mkdir(parents=True)
    # "turbidity" is present but entirely null -- a broken left join, not
    # legitimate sparsity -- should still fail.
    frame = pd.DataFrame(
        {
            "station_code": ["S1"],
            "datetime": pd.to_datetime(["2020-01-01"]),
            "ph": [7.0],
            "turbidity": [None],
        }
    )
    frame.to_parquet(output_dir / "sensor_panel.parquet", index=False)

    adapter = SOURCE_ADAPTERS["assembly"]
    artifacts = adapter.check_outputs(tmp_path)

    assert not artifacts[0].ok
    assert not any(check.ok for check in artifacts[0].checks if check.name == "has_data:turbidity")


def test_assembly_check_fetched_is_a_noop(tmp_path):
    """assembly isn't a fetch source -- it joins the other 7 -- so it uses
    SourceAdapter's default no-op check_fetched rather than a real
    implementation."""
    adapter = SOURCE_ADAPTERS["assembly"]

    assert adapter.check_fetched(tmp_path) == []
