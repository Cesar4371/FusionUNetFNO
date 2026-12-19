"""
Train / validation / test assignment of traces, at event level.

A trace goes to one of "train", "val" or "test" before segmentation, so all
the segments of a trace stay together:
- If the metadata has a `split` column (official SeisBench split), it is used,
  with "dev" meaning "val". Traces with no value get "none".
- Otherwise a fixed hash of the event ID decides, so every trace of an event
  gets the same split, on any machine: 70 / 15 / 15.
"""
import numpy as np
import hashlib

OFFICIAL_SPLITS = {"train": "train", "dev": "val", "test": "test"}
HASH_TRAIN_END = 70
HASH_VAL_END = 85


# ============================================================
# EVENT IDS
# ============================================================
def event_ids(meta):
    """
    Event ID of each trace. Traces with no event (noise) use their own trace
    name, so each one is independent.

    Parameters
    ----------
    meta : pandas.DataFrame
        Metadata table.

    Returns
    -------
    np.ndarray
        Event ID of each trace, as strings.
    """
    names = meta["trace_name"]
    for column in ("source_id", "source_id_list"):
        if column in meta.columns:
            ids = meta[column]
            return ids.where(ids.notna(), names).astype(str).to_numpy()

    return names.astype(str).to_numpy()


# ============================================================
# SPLITS
# ============================================================
def hash_split(event_id):
    """
    Fixed split of one event, from the MD5 hash of its ID (hashlib, because
    hash() changes per process).

    Parameters
    ----------
    event_id : str
        Event ID.

    Returns
    -------
    str
        "train", "val" or "test".
    """
    bucket = int(hashlib.md5(event_id.encode()).hexdigest(), 16) % 100
    if bucket < HASH_TRAIN_END:
        return "train"
    if bucket < HASH_VAL_END:
        return "val"

    return "test"


def assign_splits(meta):
    """
    Split of each trace in a metadata table.

    Parameters
    ----------
    meta : pandas.DataFrame
        Metadata table.

    Returns
    -------
    np.ndarray
        Split of each trace ("train", "val", "test" or "none"), as objects.
    """
    if "split" in meta.columns:
        labels = meta["split"].map(OFFICIAL_SPLITS).fillna("none")
        return labels.to_numpy(dtype=object)

    by_event = {}
    labels = []
    for event_id in event_ids(meta):
        if event_id not in by_event:
            by_event[event_id] = hash_split(event_id)
        labels.append(by_event[event_id])

    return np.array(labels, dtype=object)
