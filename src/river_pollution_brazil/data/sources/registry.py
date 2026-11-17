"""The data sources the command line dispatches to, and which steps each one has."""

from __future__ import annotations

# Each entry describes one data source's package and which verbs it
# supports. `phases` is None for sources with a single preprocessing step,
# or a tuple of ("extract", "aggregate") for sources whose preprocessing is
# split into raw extraction and a roll-up into sensor/ADM2 upstream panels
# (mapped onto that source's own `fetch`/`preprocess`/`assemble` actions).
SOURCE_REGISTRY = {
    "gadm": dict(package="river_pollution_brazil.data.sources.gadm", fetch=False, phases=None),
    "health": dict(package="river_pollution_brazil.data.sources.health", fetch=True, phases=None),
    "climate": dict(package="river_pollution_brazil.data.sources.climate", fetch=True, phases=("extract", "aggregate")),
    "sensor_data": dict(package="river_pollution_brazil.data.sources.sensor_data", fetch=True, phases=None),
    "land_cover": dict(package="river_pollution_brazil.data.sources.land_cover", fetch=True, phases=("extract", "aggregate")),
    "population": dict(package="river_pollution_brazil.data.sources.population", fetch=True, phases=None),
    "river_network": dict(package="river_pollution_brazil.data.sources.river_network", fetch=False, phases=None),
    "biomes": dict(package="river_pollution_brazil.data.sources.biomes", fetch=True, phases=None),
    "geology": dict(package="river_pollution_brazil.data.sources.geology", fetch=True, phases=None),
    "malaria": dict(package="river_pollution_brazil.data.sources.malaria", fetch=True, phases=None),
    "commodity_prices": dict(package="river_pollution_brazil.data.sources.commodity_prices", fetch=True, phases=None),
    "mining": dict(package="river_pollution_brazil.data.sources.mining", fetch=False, phases=None),
    "enforcement": dict(package="river_pollution_brazil.data.sources.enforcement", fetch=True, phases=None),
    "protected_areas": dict(package="river_pollution_brazil.data.sources.protected_areas", fetch=True, phases=None),
    "nightlights": dict(package="river_pollution_brazil.data.sources.nightlights", fetch=False, phases=None),
    "cloud_cover": dict(package="river_pollution_brazil.data.sources.cloud_cover", fetch=False, phases=None),
}
