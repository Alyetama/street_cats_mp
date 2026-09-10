"""Frozen interface contract shared with the candidate-mining track.

Nothing here may drift without a coordinated change on both tracks.
"""

# Exact label vocabulary. No other value may ever be written to labels.label.
LABEL_VOCAB = ("cat", "dog", "other_animal", "not_animal", "unsure")

# Labels that can be attached to an individual box in a frame_boxes task.
# `not_animal` is deliberately absent: a drawn box is by definition an animal,
# and "no animals in this frame" is expressed as an empty box list.
BOX_LABEL_VOCAB = ("cat", "dog", "other_animal", "unsure")

# Classes emitted into the YOLO detection layout, in class-id order.
YOLO_CLASSES = ("cat", "dog", "other_animal")

TASK_TYPES = ("crop_label", "frame_boxes")

SOURCE_POOLS = ("triage_cat", "hard_negatives", "nondog_gate", "other_animals", "stage_b_frame")

# queue_<name>.parquet columns. (name, required)
QUEUE_COLUMNS = (
    ("cand_id", True),
    ("task_type", True),
    ("image_id", True),
    ("det_idx", True),
    ("crop_path", False),
    ("frame_path", True),
    ("x1", False), ("y1", False), ("x2", False), ("y2", False),
    ("box_px", False),
    ("siglip_cat", False),
    ("siglip_top1", False),
    ("siglip_top1_p", False),
    ("llm_verdict", False),
    ("llm_conf", False),
    ("priority", True),
    ("source_pool", False),
    ("stratum", False),
    ("seq", True),          # REQUIRED: every record must carry its Mapillary sequence
    ("cell", False),
    ("iso3", False),
    ("cam_grp", False),
    ("camera_type", False),
    ("ts", False),
    ("is_pano", False),
    ("width", False),
    ("height", False),
)
QUEUE_REQUIRED = tuple(c for c, req in QUEUE_COLUMNS if req)
QUEUE_ALL = tuple(c for c, _ in QUEUE_COLUMNS)

# verified_<YYYYMMDD>.parquet — HUMAN labels only. Automated evidence is
# exported to a separate file (automated_<YYYYMMDD>.parquet) and must never
# be merged into these columns: the paper reports human-vs-automated agreement.
VERIFIED_COLUMNS = (
    "cand_id", "image_id", "det_idx", "seq", "label",
    "annotator", "labeled_at", "label_source", "boxes",
)

# Emitted alongside VERIFIED_COLUMNS, not part of the frozen set: the
# reviewer-corrected crop rectangle for a crop_label task, as a JSON string
# {"x1":..,"y1":..,"x2":..,"y2":..} in SOURCE-FRAME pixels (the same space as
# `boxes`). NULL means the reviewer accepted the detector's rectangle, which
# is the normal case. Consumers that predate it can ignore the column; the
# crop export re-cuts these from the frame rather than linking the pre-cut
# file, which holds the rectangle the reviewer rejected.
CROP_BOX_COLUMN = "crop_box"

# Train/val partition. The split is a deterministic function of `seq` only,
# so no sequence can ever straddle the train/val boundary.
SPLIT_COLUMN = "split"
SPLIT_KEY = "seq"


# Frame-level summary label for a frame_boxes task. Derived from the drawn
# boxes so the `label` column stays inside LABEL_VOCAB and cannot disagree
# with the box list. An empty box list is the explicit "no animals in this
# frame" confirmation and is a real, informative observation for the recall
# calibration set.
_FRAME_PRIORITY = ("cat", "dog", "other_animal", "unsure")


def derive_frame_label(boxes, requested=None):
    if boxes:
        present = {b["label"] for b in boxes}
        for lab in _FRAME_PRIORITY:
            if lab in present:
                return lab
        return "unsure"
    return "unsure" if requested == "unsure" else "not_animal"
