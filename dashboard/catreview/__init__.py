"""catreview — standalone cat review dashboard (street_cats_mp).

Independent of the street_dogs_mp dashboard: own package, own SQLite DB,
own port, own asset cache. Nothing is imported from the dogs repo.
"""
__version__ = "1.1.0"

# 1.1 adds labels.crop_box / label_events.crop_box -- the reviewer-corrected
# crop rectangle. db.MIGRATIONS upgrades a 1.0 file in place; no data moves.
SCHEMA_VERSION = "1.1"
