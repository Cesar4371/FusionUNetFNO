from pathlib import Path
import pandas as pd
import yaml
import os


# =============================================================================
# CONFIGURATION FILE
# =============================================================================
def expand_path(value):
    """
    Expands "~" in a path or in every path of a list.

    Parameters
    ----------
    value : str or list of str
        Path(s) from the configuration.

    Returns
    -------
    str or list of str
        The same path(s), with "~" replaced by the home folder.
    """
    if isinstance(value, list):
        return [os.path.expanduser(v) for v in value]
    path = os.path.expanduser(value)

    return path


def load_config(path="./configs/fufno.yaml"):
    """
    Reads a YAML configuration file. The dataset paths (data.datasets hdf5 and
    metadata, data.held_out) may start with "~".

    Parameters
    ----------
    path : str, optional
        Path to the YAML file. Default is "./configs/fufno.yaml".

    Returns
    -------
    dict
        Configuration dictionary.
    """
    with open(path) as file:
        cfg = yaml.safe_load(file)

    # Dataset paths: "~" -> home folder
    data = cfg.get("data", {})
    for d in data.get("datasets", []):
        for key in ("hdf5", "metadata"):
            if key in d:
                d[key] = expand_path(d[key])
    for name, files in (data.get("held_out") or {}).items():
        data["held_out"][name] = expand_path(files)

    return cfg


# =============================================================================
# MODEL
# =============================================================================
def model_args(cfg, variant=None, ablation=None):
    """
    Arguments of FusionUNetFNO: the `model` section, the variant and the
    ablation, in that order, so an ablation can replace a value such as `modes`.

    Parameters
    ----------
    cfg : dict
        Configuration dictionary from `load_config`.
    variant : int or None, optional
        Key of `variants`. If None, uses `model.variant`.
    ablation : str or None, optional
        Key of `ablations`. If None, uses `model.ablation`.

    Returns
    -------
    dict
        Keyword arguments of FusionUNetFNO.
    """
    m = cfg["model"]
    args = {k: m[k] for k in ("input_channels", "modes", "fs0", "f_max", "nyq_frac", "df_knot")}

    # Final design (2026-11-11): no third output unless an ablation sets it
    if "use_aux_head" in m:
        args["use_aux_head"] = m["use_aux_head"]

    args.update(cfg["variants"][m["variant"] if variant is None else variant])
    args.update(cfg["ablations"][m["ablation"] if ablation is None else ablation])

    return args


def build_model(cfg, variant=None, ablation=None):
    """
    FusionUNetFNO for a variant and an ablation (see `model_args`).

    The ablation `original` builds the paper's model in models/FU_original.py
    (spectral layer keeps the first `modes` rFFT bins, no physical cutoff);
    it takes only input_channels, base_ch, base_norm and modes, and always
    has 3 outputs. Every other ablation builds models/FU.py.

    Parameters
    ----------
    cfg : dict
        Configuration dictionary from `load_config`.
    variant : int or None, optional
        Key of `variants`. If None, uses `model.variant`.
    ablation : str or None, optional
        Key of `ablations`. If None, uses `model.ablation`.

    Returns
    -------
    torch.nn.Module
        The model, on the CPU, with an `n_outputs` attribute.
    """
    args = model_args(cfg, variant, ablation)

    if args.pop("original", False):
        import models.FU_original as fu_original
        model = fu_original.FusionUNetFNO(
            **{k: args[k] for k in ("input_channels", "base_ch", "base_norm", "modes")}
        )
        model.n_outputs = 3

        return model

    import models.FU as fu
    model = fu.FusionUNetFNO(**args)

    return model


# =============================================================================
# DATASETS
# =============================================================================
def load_excluded(names, ids_dir="./splits"):
    """
    Reads the event IDs written by utils.split_audit, to pass to SeismoDataset
    as `excluded_events`. A missing file raises an error, so events are never
    kept by accident.

    Parameters
    ----------
    names : list of str
        Dataset names, in the same order as the `datasets` list.
    ids_dir : str, optional
        Folder with the excluded_<name>.txt files. Default is "./splits".

    Returns
    -------
    list of set of str
        One set of event IDs per dataset.
    """
    excluded = [
        set(Path(ids_dir, f"excluded_{name}.txt").read_text().splitlines())
        for name in names
    ]

    return excluded


def build_datasets(cfg):
    """
    Builds the `datasets` list expected by SeismoDataset, reading the
    metadata CSV files listed in the configuration.

    Parameters
    ----------
    cfg : dict
        Configuration dictionary from `load_config`.

    Returns
    -------
    list of dict
        One dictionary per dataset with keys hdf5, metadata, length,
        traces, cols, fs_col, component_order and component_col.
    """
    datasets = []
    for d in cfg["data"]["datasets"]:
        if isinstance(d["metadata"], list):
            metadata = [pd.read_csv(m, low_memory=False) for m in d["metadata"]]
        else:
            metadata = pd.read_csv(d["metadata"], low_memory=False)

        datasets.append({
            "hdf5": d["hdf5"],
            "metadata": metadata,
            "length": d["length"],
            "traces": d["traces"],
            "fs_col": d.get("fs_col"),
            **component_spec(d),
            "cols": d["cols"],
        })

    return datasets


def component_spec(d):
    """
    Channel order of one dataset entry of the config (2026-11-21). One of the
    two keys is required: the datasets are stored in different channel orders
    (ETHZ, INSTANCE ZNE; the others ENZ), and SeismoDataset reorders every
    window to ENZ from these.

    Parameters
    ----------
    d : dict
        One entry of `data.datasets`.

    Returns
    -------
    dict
        {"component_order": ..., "component_col": ...}; the missing one is None.
    """
    if not (d.get("component_order") or d.get("component_col")):
        raise ValueError(
            f"Dataset {d.get('name', '?')}: set component_order (e.g. ENZ, ZNE) "
            "or component_col in configs/fufno.yaml"
        )

    spec = {
        "component_order": d.get("component_order"),
        "component_col": d.get("component_col"),
    }

    return spec
