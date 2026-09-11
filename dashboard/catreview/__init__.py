"""catreview — standalone cat review dashboard (street_cats_mp).

Independent of the street_dogs_mp dashboard: own package, own SQLite DB,
own port, own asset cache. Nothing is imported from the dogs repo.
"""
__version__ = "1.2.0"

# 1.1 adds labels.crop_box / label_events.crop_box -- the reviewer-corrected
# crop rectangle. db.MIGRATIONS upgrades a 1.0 file in place; no data moves.
#
# 1.2 adds tasks.lon / tasks.lat -- where the picture was taken, for the map.
# Deliberately NOT in the queue contract: queue_<name>.parquet carries no
# coordinates, so the loader leaves them NULL and `backfill-coords` fills them
# from the Mapillary metadata. Everything that reads them treats NULL as
# "not known", so a database that has never been backfilled still works.
SCHEMA_VERSION = "1.2"
