from __future__ import annotations

from pathlib import Path

from river_pollution_brazil.data.shared.paths import processed_dir, source_root
from river_pollution_brazil.data.shared.paths import raw_dir as _shared_raw_dir

# Geological Survey of Brazil (SGB) geoportal, ArcGIS REST. Each layer is
# returned in a single request: the services reject pagination, and the
# occurrence layer's maxRecordCount (100,000) is above its size.
SGB_REST_URL = "https://geoportal.sgb.gov.br/server/rest/services"
SGB_LAYERS = {
    # Geobank mineral occurrences, all substances (points).
    "occurrences": "geologia/ocorrencias/MapServer/0",
    # "Províncias e Distritos Auríferos do Brasil" (Informe de Recursos
    # Minerais, Série Ouro 18, 2022), polygons.
    "gold_provinces": "Províncias_e_Distritos_Auríferos_do_Brasil/MapServer/0",
    "gold_districts": "Províncias_e_Distritos_Auríferos_do_Brasil/MapServer/1",
}
OCCURRENCE_FIELDS = (
    "OBJECTID", "ID_OCORRENCIA", "MUNICIPIO", "UF", "TOPONIMIA", "PROVINCIA",
    "STATUS_ECONOMICO", "IMPORTANCIA", "SITUACAO_MINA", "SITUACAO_GARIMPO",
    "MOTIVO_INATIVIDADE_GARIMPO", "SUBSTANCIAS", "MORFOLOGIA", "CLASSES_UTILITARIAS",
    "ROCHAS_HOSPEDEIRAS", "DATA_CADASTRO", "METODO_GEOPOSICIONAMENTO",
)
SGB_GOLD_FILENAME = "sgb_gold.gpkg"

GOLD_SUBSTANCE = "Ouro"
# Tin is the other-minerals placebo: garimpo-mined (cassiterite in Rondônia)
# without mercury.
TIN_SUBSTANCE = "Estanho"
ALLUVIAL_HOSTS = r"Alúvio|Aluvi|Cascalho|Elúvio|Colúvio|Sedimento detrit"

# Occurrence positions are mostly digitized from 1:250,000 and 1:100,000
# sheets, so points just outside every (simplified) municipality are assigned
# to the nearest one within this distance; the rest are dropped.
NEAREST_MUNICIPALITY_MAX_DISTANCE_M = 5_000

MUN_ID_COLUMN = "mun_id"
AREA_COLUMN = "area_km2"
GOLD_OCCURRENCE_COLUMN = "gold_occurrences"
ALLUVIAL_COLUMN = "gold_occurrences_alluvial"
# `STATUS_ECONOMICO` value -> count column. Only the never-exploited
# occurrences are predetermined geology: garimpo and mine occurrences were
# largely recorded where mining already was.
STATUS_COLUMNS = {
    "Não explotado": "gold_occurrences_unexploited",
    "Garimpo": "gold_occurrences_garimpo",
    "Mina": "gold_occurrences_mine",
    "Indeterminado": "gold_occurrences_undetermined",
}
TIN_OCCURRENCE_COLUMN = "tin_occurrences"
TIN_UNEXPLOITED_COLUMN = "tin_occurrences_unexploited"
# Occurrences inside protected areas that bar mining and were in force by 2012
# (`protected_areas`): lead 1's IGD exposure and its tin placebo.
GOLD_PROTECTED_COLUMN = "gold_occurrences_protected"
GOLD_UNEXPLOITED_PROTECTED_COLUMN = "gold_occurrences_unexploited_protected"
TIN_PROTECTED_COLUMN = "tin_occurrences_protected"
DISTRICT_SHARE_COLUMN = "gold_district_share"
PROVINCE_SHARE_COLUMN = "gold_province_share"
COUNT_COLUMNS = (
    GOLD_OCCURRENCE_COLUMN, *STATUS_COLUMNS.values(), ALLUVIAL_COLUMN, TIN_OCCURRENCE_COLUMN, TIN_UNEXPLOITED_COLUMN,
    GOLD_PROTECTED_COLUMN, GOLD_UNEXPLOITED_PROTECTED_COLUMN, TIN_PROTECTED_COLUMN,
)
ADM2_COLUMNS = (MUN_ID_COLUMN, AREA_COLUMN, *COUNT_COLUMNS, DISTRICT_SHARE_COLUMN, PROVINCE_SHARE_COLUMN)

DEFAULT_ADM2_OUTPUT_PATH = str(processed_dir(".", "geology") / "geology_adm2.parquet")
DEFAULT_ADM2_UPSTREAM_OUTPUT_PATH = str(processed_dir(".", "geology") / "geology_adm2_upstream.parquet")

# Products of the aggregate step: occurrences and province/district shares
# inside each municipality, or occurrences upstream along the river network.
ADM2_PRODUCT = "adm2"
UPSTREAM_PRODUCT = "upstream"
PRODUCTS = (ADM2_PRODUCT, UPSTREAM_PRODUCT)

# Upstream counts: occurrence group -> (substance, `STATUS_ECONOMICO` value or
# None for all, alluvial only, inside protected areas only).
UPSTREAM_GROUPS = {
    "gold": (GOLD_SUBSTANCE, None, False, False),
    "gold_unexploited": (GOLD_SUBSTANCE, "Não explotado", False, False),
    "gold_garimpo": (GOLD_SUBSTANCE, "Garimpo", False, False),
    "gold_mine": (GOLD_SUBSTANCE, "Mina", False, False),
    "gold_alluvial": (GOLD_SUBSTANCE, None, True, False),
    "tin": (TIN_SUBSTANCE, None, False, False),
    "gold_protected": (GOLD_SUBSTANCE, None, False, True),
    "gold_unexploited_protected": (GOLD_SUBSTANCE, "Não explotado", False, True),
    "tin_protected": (TIN_SUBSTANCE, None, False, True),
}
# Upstream reaches (km along the river network from the upstream end of the
# municipality's trenches, as the land-cover rings); None is unlimited.
UPSTREAM_REACHES_KM = {"50": 50.0, "200": 200.0, "all": None}
# Moreno-Louzada's exposure: deposits in Otto level-4 sub-basins upstream or
# downstream (Pfafstetter coding, same level-3 basin) of any sub-basin the
# municipality intersects. Binary, for these groups.
OTTO_LEVEL = 4
OTTO_GROUPS = ("gold", "gold_unexploited", "tin", "gold_unexploited_protected", "tin_protected")


def upstream_count_column(group, reach):
    return f"{group}_upstream_{reach}"


def otto_column(group, direction):
    return f"{group}_{direction}_otto{OTTO_LEVEL}"


UPSTREAM_COLUMNS = (
    MUN_ID_COLUMN,
    *(upstream_count_column(group, reach) for group in UPSTREAM_GROUPS for reach in UPSTREAM_REACHES_KM),
    *(otto_column(group, direction) for group in OTTO_GROUPS for direction in ("upstream", "downstream")),
)


def geology_dir(root_dir: str | Path = ".") -> Path:
    return source_root(root_dir, "geology")


def raw_dir(root_dir: str | Path = ".") -> Path:
    return _shared_raw_dir(root_dir, "geology")


def gpkg_path(root_dir: str | Path = ".") -> Path:
    return raw_dir(root_dir) / SGB_GOLD_FILENAME
