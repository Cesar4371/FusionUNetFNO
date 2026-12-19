"""
Audit of the data splits. Run from the repo root:

    python -m utils.split_audit

Reads the metadata files in configs/fufno.yaml and writes:
- logs/split_report.txt: counts per split, events found in more than one split,
  events or traces shared between datasets, and the events removed.
- splits/excluded_<dataset>.txt: the event IDs SeismoDataset must skip.
- splits/<dataset>_<split>.txt: the event IDs of each split, after that removal.

Files in `data.datasets` get their split from data.splits.assign_splits; files
in `data.held_out` are all "test".

Matching rules between datasets:
- Same event: origin time within 2 s and epicentre within 10 km. Every event
  within the 2 s is checked, not only the nearest.
- Same trace: same network.station and trace start within 1 s (nearest only).

Removal: when two datasets share an event in different splits, it is removed
from the later split, in the order train, val, test. So test and validation
share nothing with training, and test shares nothing with validation. Events
in the same split of both datasets stay.
"""
import data.splits as dsp
import utils.config as uc
from pathlib import Path
import pandas as pd
import numpy as np

COLUMNS = {
    "lat": ["source_latitude", "source_latitude_deg"],
    "lon": ["source_longitude", "source_longitude_deg"],
    "network": ["network_code", "station_network_code"],
    "station": ["receiver_code", "station_code"],
}
ROLES = ["train", "val", "test"]
ROLE_ORDER = {role: i for i, role in enumerate(ROLES)}
EPOCH = pd.Timestamp("1970-01-01", tz="UTC")


# =============================================================================
# METADATA
# =============================================================================
def _first_column(meta, names):
    """
    First column of `meta` found in `names`.

    Parameters
    ----------
    meta : pandas.DataFrame
        Metadata of one file.
    names : list of str
        Candidate column names, in order of preference.

    Returns
    -------
    pandas.Series
        The column, or NaN for every row if none is found.
    """
    for name in names:
        if name in meta.columns:
            return meta[name]

    return pd.Series(np.nan, index=meta.index)


def _times(meta, column):
    """
    Column of `meta` as UTC times.

    Parameters
    ----------
    meta : pandas.DataFrame
        Metadata of one file.
    column : str
        Column name.

    Returns
    -------
    pandas.Series
        UTC times; NaT where the value can't be read or the column is missing.
    """
    if column not in meta.columns:
        return pd.Series(pd.NaT, index=meta.index, dtype="datetime64[ns, UTC]")

    times = pd.to_datetime(
        meta[column],
        errors="coerce",
        utc=True,
        format="mixed",
    )

    return times


def load_table(path, dataset, role=None):
    """
    Reads one metadata file, one row per trace.

    Parameters
    ----------
    path : str
        Path to the metadata CSV file.
    dataset : str
        Dataset name.
    role : str or None, optional
        Split of every trace. If None, the split comes from data.splits.

    Returns
    -------
    pandas.DataFrame
        Columns dataset, event, role, origin, start, lat, lon and station.
    """
    meta = pd.read_csv(path, low_memory=False)
    table = pd.DataFrame({
        "dataset": dataset,
        "event": dsp.event_ids(meta),
        "role": dsp.assign_splits(meta) if role is None else role,
        "origin": _times(meta, "source_origin_time"),
        "start": _times(meta, "trace_start_time"),
        "lat": pd.to_numeric(_first_column(meta, COLUMNS["lat"]), errors="coerce"),
        "lon": pd.to_numeric(_first_column(meta, COLUMNS["lon"]), errors="coerce"),
        "station": (_first_column(meta, COLUMNS["network"]).astype(str) + "."
                    + _first_column(meta, COLUMNS["station"]).astype(str)),
    })

    return table


def load_all(cfg):
    """
    Reads every metadata file of `data.datasets` and `data.held_out`.

    Parameters
    ----------
    cfg : dict
        Configuration dictionary from utils.config.load_config.

    Returns
    -------
    pandas.DataFrame
        The tables of `load_table`, concatenated.
    """
    tables = []
    for entry in cfg["data"]["datasets"]:
        paths = entry["metadata"]
        for path in [paths] if isinstance(paths, str) else paths:
            print(f"reading {path}")
            tables.append(load_table(path, entry["name"]))

    for name, paths in cfg["data"].get("held_out", {}).items():
        for path in paths:
            print(f"reading {path}")
            tables.append(load_table(path, name, role="test"))

    table = pd.concat(tables, ignore_index=True)

    return table


# =============================================================================
# MATCHING
# =============================================================================
def _km(lat1, lon1, lat2, lon2):
    """
    Great-circle distance (haversine).

    Parameters
    ----------
    lat1, lon1, lat2, lon2 : numpy.ndarray
        Coordinates of the two points, in degrees.

    Returns
    -------
    numpy.ndarray
        Distance in km.
    """
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = (np.sin((lat2 - lat1) / 2) ** 2
         + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2)

    return 6371.0 * 2 * np.arcsin(np.sqrt(a))


def _seconds(times):
    """
    UTC times as seconds since 1970-01-01.

    Parameters
    ----------
    times : pandas.Series
        UTC times.

    Returns
    -------
    numpy.ndarray
        Seconds.
    """
    seconds = ((times - EPOCH) / pd.Timedelta("1s")).to_numpy()

    return seconds


def shared_events(a, b, max_s=2.0, max_km=10.0):
    """
    Pairs of events of two datasets that match in time and place. Every
    candidate within `max_s` is checked, not only the nearest.

    Parameters
    ----------
    a, b : pandas.DataFrame
        Tables of two datasets, from `load_table`.
    max_s : float, optional
        Largest difference of origin time, in seconds. Default is 2.0.
    max_km : float, optional
        Largest epicentral distance, in km. Default is 10.0.

    Returns
    -------
    pandas.DataFrame or None
        One row per pair, with columns event_a, role_a, event_b, role_b;
        None if a table has no event with origin time and coordinates.
    """
    a = a.dropna(subset=["origin", "lat", "lon"]).drop_duplicates("event")
    b = b.dropna(subset=["origin", "lat", "lon"]).drop_duplicates("event").sort_values("origin")
    if a.empty or b.empty:
        return None

    time_a, time_b = _seconds(a["origin"]), _seconds(b["origin"])
    first = np.searchsorted(time_b, time_a - max_s, side="left")
    count = np.searchsorted(time_b, time_a + max_s, side="right") - first
    in_a = np.repeat(np.arange(len(a)), count)
    # Positions in b: first, first + 1, ... for each event of a
    in_b = np.arange(count.sum()) - np.repeat(np.cumsum(count) - count, count) + np.repeat(first, count)
    near = _km(
        a["lat"].to_numpy()[in_a],
        a["lon"].to_numpy()[in_a],
        b["lat"].to_numpy()[in_b],
        b["lon"].to_numpy()[in_b],
    ) <= max_km
    in_a, in_b = in_a[near], in_b[near]
    pairs = pd.DataFrame({
        "event_a": a["event"].to_numpy()[in_a],
        "role_a": a["role"].to_numpy()[in_a],
        "event_b": b["event"].to_numpy()[in_b],
        "role_b": b["role"].to_numpy()[in_b],
    })

    return pairs


def shared_traces(a, b):
    """
    Traces of two datasets with the same network.station and a start time
    within 1 s (nearest trace only).

    Parameters
    ----------
    a, b : pandas.DataFrame
        Tables of two datasets, from `load_table`.

    Returns
    -------
    pandas.DataFrame or None
        One row per trace of `a` with a match, with columns start, station,
        role_a, event_a, role_b, event_b; None if a table has no start time.
    """
    a = a.dropna(subset=["start"]).sort_values("start")
    b = b.dropna(subset=["start"]).sort_values("start")
    if a.empty or b.empty:
        return None

    pairs = pd.merge_asof(
        a[["start", "station", "role", "event"]],
        b[["start", "station", "role", "event"]],
        on="start",
        by="station",
        direction="nearest",
        tolerance=pd.Timedelta("1s"),
        suffixes=("_a", "_b"),
    ).dropna(subset=["role_b"])

    return pairs


# =============================================================================
# REPORT
# =============================================================================
def _role_counts(matched):
    """
    Report lines with the number of matches per pair of splits.

    Parameters
    ----------
    matched : pandas.DataFrame
        Pairs from `shared_events` or `shared_traces`.

    Returns
    -------
    list of str
        One line per pair of splits, or ["    none"].
    """
    if matched.empty:
        return ["    none"]

    counts = matched.groupby(["role_a", "role_b"]).size()

    return [f"    {a} / {b}: {n}" for (a, b), n in counts.items()]


def _later_events(pairs):
    """
    Events that sit in the later split of their pair.

    Parameters
    ----------
    pairs : pandas.DataFrame
        Pairs from `shared_events` or `shared_traces`.

    Returns
    -------
    tuple of set
        (events of a, events of b) to remove.
    """
    order_a = pairs["role_a"].map(ROLE_ORDER)
    order_b = pairs["role_b"].map(ROLE_ORDER)
    later_a = set(pairs.loc[order_a > order_b, "event_a"])
    later_b = set(pairs.loc[order_b > order_a, "event_b"])

    return later_a, later_b


def main(
    config="./configs/fufno.yaml",
    report="./logs/split_report.txt",
    ids_dir="./splits",
):
    """
    Runs the audit and writes the report and the event ID files.

    Parameters
    ----------
    config : str, optional
        Path to the YAML configuration. Default is "./configs/fufno.yaml".
    report : str, optional
        Path of the report. Default is "./logs/split_report.txt".
    ids_dir : str, optional
        Folder of the event ID files. Default is "./splits".
    """
    table = load_all(uc.load_config(config))
    Path(ids_dir).mkdir(exist_ok=True)
    names = list(table["dataset"].unique())
    excluded = {name: set() for name in names}

    # Events and traces shared between datasets
    shared = ["", "== Shared between datasets (split in first / split in second) =="]
    for i, first in enumerate(names):
        for second in names[i + 1:]:
            a, b = table[table["dataset"] == first], table[table["dataset"] == second]
            shared.append(f"{first} / {second}")
            for label, pairs in (("same event", shared_events(a, b)), ("same trace", shared_traces(a, b))):
                if pairs is None:
                    shared.append(f"  {label}: not checked, columns missing")
                    continue
                shared.append(f"  {label}: {len(pairs)}")
                shared += _role_counts(pairs)
                later_a, later_b = _later_events(pairs)
                excluded[first] |= later_a
                excluded[second] |= later_b

    # Counts per split and event ID files
    lines = ["== Traces and events per split (removed = shared with an earlier split of another dataset) =="]
    for name in names:
        rows = table[table["dataset"] == name]
        lines.append(name)
        for role in ROLES + ["none"]:
            part = rows[rows["role"] == role]
            if part.empty:
                continue
            kept = part[~part["event"].isin(excluded[name])]
            lines.append(
                f"  {role}: {len(kept)} traces, {kept['event'].nunique()} events kept; "
                f"removed {len(part) - len(kept)} traces, "
                f"{part['event'].nunique() - kept['event'].nunique()} events"
            )
            if role != "none":
                ids = sorted(kept["event"].unique())
                Path(ids_dir, f"{name}_{role}.txt").write_text("\n".join(ids) + "\n")

        in_many = (rows[rows["role"] != "none"].groupby("event")["role"].nunique() > 1).sum()
        lines.append(f"  events in more than one split: {in_many}")
        Path(ids_dir, f"excluded_{name}.txt").write_text("".join(f"{e}\n" for e in sorted(excluded[name])))

    Path(report).write_text("\n".join(lines + shared) + "\n")
    print(f"wrote {report} and {ids_dir}/")


if __name__ == "__main__":
    main()
