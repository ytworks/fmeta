"""Configuration: one YAML file, mapped onto the settings dataclasses.

The official defaults are the defaults of the dataclasses. The presets (``presets/*.yaml``,
written by ``fmeta init --preset NAME``) show every key with its default, its unit and what it
does; a configuration may name one (``preset: membrane``) and hold only what it changes. The
reasons for the values are in ``docs/configuration.md`` (FM-D16).
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import yaml

from .engine.backend import BACKENDS
from .engine.equilibration import EquilibrationSettings
from .engine.grid import BiasSettings
from .engine.platform import check_devices
from .funnel.autodetect import AutoFunnelSettings
from .system.builder import MembraneSettings, SystemSettings
from .system.ligand import DEFAULT_FORCEFIELD

PRESETS = ("soluble", "membrane")
TASKS = ("apo-to-holo", "holo-to-apo", "binding")


def normalize_evaluation_ligand(value) -> str | list[str] | None:
    """Use one stable identity for a residue group, retaining the scalar form for one residue."""
    if value is None:
        return None
    items = [value] if isinstance(value, str) else value
    if not isinstance(items, list) or not items or not all(isinstance(item, str) for item in items):
        raise ValueError("evaluation_ligand requires one selector or a nonempty list of selectors")
    from .system.inputs import ligand_fields

    selectors = sorted(":".join(ligand_fields(item)) for item in items)
    if len(set(selectors)) != len(selectors):
        raise ValueError("duplicate ligand residue in evaluation_ligand")
    return selectors[0] if len(selectors) == 1 else selectors


def preset_text(name, task="binding") -> str:
    """The preset ``name`` as it is packaged: a full configuration with units and explanations."""
    if name not in PRESETS:
        raise ValueError(f"unknown preset {name!r}; choose from: {', '.join(PRESETS)}")
    if task not in TASKS:
        raise ValueError(f"unknown task {task!r}")
    if task != "binding":
        template = (Path(__file__).parent / "presets" / f"{task}.yaml").read_text()
        return template.replace("preset: soluble", f"preset: {name}")
    return (Path(__file__).parent / "presets" / f"{name}.yaml").read_text()


def on_preset(name, data: dict) -> dict:
    """The configuration ``data`` on top of the preset ``name``: the keys of ``data`` win."""
    preset = yaml.safe_load(preset_text(name))
    merged = dict(data)
    for section, values in preset.items():
        if section not in ("input", "membrane"):      # the file names of a preset are placeholders
            merged[section] = {**values, **(data.get(section) or {})}
    system = data.get("system") or {}
    if "ligand_method" in system and "ligand_forcefield" not in system:
        del merged["system"]["ligand_forcefield"]     # the pinned force field of that method
    # membrane: absent: as the preset; true: the bilayer of the preset, or the default one;
    # a mapping: on top of the bilayer of the preset; false or null: no bilayer
    membrane = data["membrane"] if "membrane" in data else preset.get("membrane")
    if membrane is True:
        membrane = {}
    if isinstance(membrane, dict):
        membrane = {**(preset.get("membrane") or {}), **membrane}
    merged["membrane"] = membrane
    return merged


@dataclass
class InputConfig:
    protein: Optional[str] = None            # PDB / mmCIF of the protein (oriented, if membrane)
    ligand: Optional[str] = None             # posed ligand: SDF / MOL / MOL2 with hydrogens
    # ... or a complex file from which the ligand residue is cut out:
    complex: Optional[str] = None            # PDB / mmCIF holding protein and ligand
    ligand_resname: Optional[str] = None     # residue name of the ligand in the complex
    ligand_smiles: Optional[str] = None      # its SMILES (protonation state to simulate): required
    ligand_chain: Optional[str] = None       # to pick one of several copies
    ligand_resid: Optional[str] = None
    ligand_icode: Optional[str] = None
    ligand_residues: Optional[list[str]] = None  # RESNAME:CHAIN:RESID[:ICODE] for a single ligand
    sequence: Optional[str] = None         # FASTA file, one record per protein chain
    msa: Optional[str | dict[str, str]] = None  # local A3M or mapping of chain IDs to paired CSVs
    pocket_groups: Optional[list[list[str]]] = None  # four groups of chain:residue selectors


@dataclass
class RunConfig:
    length_ns: float = 100.0                 # per replica
    replicas: int = 5                        # independent runs (separate biases), for error bars
    walkers: int = 1                         # walkers sharing one bias within each replica
    walker_sync_hills: int = 1               # a walker reads the others' hills every N of its own
    timestep_fs: float = 4.0                 # needs hydrogen mass repartitioning above 2 fs
    friction: float = 1.0                    # 1/ps
    pace_ps: float = 1.0                     # time between hills
    platform: str = "auto"                   # auto, CUDA, OpenCL, HIP, CPU, Reference
    precision: str = "mixed"
    backend: str = "auto"                    # auto, cupotential, openmm (FM-D18)
    mode: str = "auto"                       # auto, parallel (one replica per GPU), sequential (one GPU)
    gpus: Optional[list | str] = None        # device numbers, or "all": every GPU that is visible
    per_gpu: int = 1                         # replicas that share one GPU at a time (above 1: with NVIDIA MPS)
    checkpoint_ps: float = 250.0
    trajectory_ps: float = 100.0             # 0 disables the trajectory
    trajectory_solute_only: bool = True
    seed: int = 0                            # 0: random; else replica i, walker w: seed + 1000 i + w


@dataclass
class EnsembleSettings:
    """Options shared by pilot dynamics, sampling and independent stability checks."""

    models: int = 5
    max_prediction_batches: int = 4
    model_index: int = 0                   # assigned inside a multi-start job
    keep_metals: bool = True
    contact_k: float = 250.0
    contact_tolerance_nm: float = 0.05
    pocket_cv: str = "contacts-water"
    pilot_ps: float = 100.0
    adapt_bias: bool = True
    adapt_height: bool = True
    candidates: int = 10
    validation_ps: float = 100.0
    validation_repeats: int = 2
    min_contact_fraction: float = 0.3
    min_retention: float = 0.7
    max_pocket_drift_nm: float = 0.25
    max_pose_drift_nm: float = 0.3

    def __post_init__(self):
        for key, lo, hi in [("models", 1, 5), ("model_index", 0, 4), ("candidates", 5, 100),
                            ("validation_repeats", 1, 100), ("max_prediction_batches", 1, 100)]:
            value = getattr(self, key)
            if type(value) is not int or not lo <= value <= hi:
                raise ValueError(f"ensemble.{key} must be an integer in [{lo}, {hi}]")
        for key in ("keep_metals", "adapt_bias", "adapt_height"):
            if type(getattr(self, key)) is not bool:
                raise ValueError(f"ensemble.{key} must be true or false")
        for key in ("contact_k", "contact_tolerance_nm", "pilot_ps", "validation_ps",
                    "min_contact_fraction", "min_retention", "max_pocket_drift_nm", "max_pose_drift_nm"):
            value = getattr(self, key)
            if (type(value) not in (int, float) or not math.isfinite(value) or value < 0
                    or (value == 0 and key not in ("contact_k", "contact_tolerance_nm"))
                    or (key in ("min_retention", "min_contact_fraction") and value > 1)):
                raise ValueError(f"invalid ensemble.{key}")
        if self.pocket_cv not in ("widths", "contacts-water", "torsion-rg"):
            raise ValueError("ensemble.pocket_cv must be widths, contacts-water or torsion-rg")


@dataclass
class Config:
    input: InputConfig = field(default_factory=InputConfig)
    system: SystemSettings = field(default_factory=SystemSettings)
    membrane: Optional[MembraneSettings] = None
    funnel: AutoFunnelSettings = field(default_factory=AutoFunnelSettings)
    funnel_overrides: dict = field(default_factory=dict)   # e.g. {upper: 4.0, k_wall: 10000}
    metad: BiasSettings = field(default_factory=BiasSettings)
    equilibration: EquilibrationSettings = field(default_factory=EquilibrationSettings)
    run: RunConfig = field(default_factory=RunConfig)
    task: str = "binding"
    ensemble: Optional[EnsembleSettings] = None
    evaluation: Optional[str] = None       # held-out structure, opened only after selection
    evaluation_ligand: str | list[str] | None = None  # one ligand in the evaluation structure

    def __post_init__(self):
        if self.task not in TASKS:
            raise ValueError(f"task must be one of {TASKS}")
        if self.input.ligand_residues is not None:
            group = self.input.ligand_residues
            if (self.task != "holo-to-apo" or not isinstance(group, list) or not group
                    or not all(isinstance(s, str) and s.strip() for s in group)):
                raise ValueError("input.ligand_residues requires a nonempty list for holo-to-apo")
            if any(getattr(self.input, f"ligand_{k}") is not None for k in ("resname", "chain", "resid", "icode")):
                raise ValueError("do not mix ligand_residues with single-residue selection")
        if self.evaluation_ligand is not None and (not self.evaluation or self.task != "apo-to-holo"):
            raise ValueError("evaluation_ligand requires an apo-to-holo evaluation target")
        self.evaluation_ligand = normalize_evaluation_ligand(self.evaluation_ligand)
        if self.ensemble is not None:
            if self.task == "binding" or self.run.walkers != 1 or self.metad.bias_factor is None:
                raise ValueError("ensemble requires a structure task and independent WT replicas (walkers: 1)")
            if self.input.pocket_groups and self.ensemble.pocket_cv != "widths":
                raise ValueError("manual pocket_groups require ensemble.pocket_cv: widths")
            if self.run.trajectory_solute_only:
                raise ValueError("unbiased validation requires full trajectories (trajectory_solute_only: false)")
        if self.evaluation is not None and (not self.ensemble or not isinstance(self.evaluation, str)):
            raise ValueError("evaluation requires an ensemble task and a target structure path")
        self.metad.temperature = self.system.temperature     # one temperature for everything
        dt = self.run.timestep_fs / 1000.0
        self.metad.pace = max(1, round(self.run.pace_ps / dt))
        if self.run.timestep_fs > 2.0 and not self.system.hydrogen_mass:
            raise ValueError("a time step above 2 fs needs system.hydrogen_mass (e.g. 1.5)")
        check_devices(self.run.mode, self.run.gpus, self.run.per_gpu)
        if self.run.backend not in BACKENDS:
            raise ValueError(f"run.backend must be one of {BACKENDS}, not {self.run.backend!r}")
        # the ligand force field is named, so that a saved configuration says which one was used
        if self.system.ligand_forcefield is None:
            self.system.ligand_forcefield = DEFAULT_FORCEFIELD.get(self.system.ligand_method)
        if self.task != "binding":
            if self.membrane:
                if self.membrane.orient == "auto":
                    raise ValueError("structure generation requires an OPM-oriented input, remove orient: auto")
                self.membrane.orient = "input"
            if self.run.pace_ps <= 0 or self.run.trajectory_ps < self.metad.pace * dt:
                raise ValueError("structure export requires a positive trajectory interval of at least one hill")
            if self.run.replicas < 1 or self.run.walkers < 1:
                raise ValueError("structure generation needs at least one replica and walker")
            if self.task == "holo-to-apo":
                if self.metad.reflect or self.funnel_overrides or self.metad.bias_factor is None:
                    raise ValueError("holo-to-apo needs well-tempered hills without reflection or a funnel")

    @classmethod
    def from_dict(cls, data: dict, base_dir=None) -> "Config":
        data = dict(data or {})
        options = data.get("ensemble")
        if options is not None and options is not False:
            if options is True:
                options = {}
            if not isinstance(options, dict):
                raise ValueError("ensemble must be true, false or a mapping")
            options = dict(options)
            data["run"] = {"trajectory_solute_only": False, **(data.get("run") or {})}
            if data.get("task") == "holo-to-apo":
                if (data.get("input") or {}).get("pocket_groups"):
                    options.setdefault("pocket_cv", "widths")
                kind = options.get("pocket_cv", "contacts-water")
                if kind != "widths":
                    data["metad"] = {"sigma_s": 0.03, "sigma_rho": 0.2 if kind == "contacts-water" else 0.03,
                                     **(data.get("metad") or {})}
        if data.get("task") == "holo-to-apo":
            # Override the funnel defaults before applying a preset. Explicit settings still win.
            data["metad"] = dict({"reflect": False, "bias_factor": 12.0, "height": 1.0,
                                  "sigma_s": 0.05, "sigma_rho": 0.05}, **(data.get("metad") or {}))
            data["run"] = {"pace_ps": 2.0, **(data.get("run") or {})}
        if "preset" in data:
            data = on_preset(data.pop("preset"), data)
        sections = {f.name: f for f in dataclasses.fields(cls)}
        unknown = set(data) - set(sections)
        if unknown:
            raise ValueError(f"unknown configuration section(s): {', '.join(sorted(unknown))}")

        def build(kind, values):
            values = dict(values or {})
            names = {f.name for f in dataclasses.fields(kind)}
            extra = set(values) - names
            if extra:
                raise ValueError(f"unknown option(s) for {kind.__name__}: {', '.join(sorted(extra))}")
            return kind(**values)

        membrane = data.get("membrane")
        if membrane is True:
            membrane = {}
        metad = dict(data.get("metad") or {})
        metad.pop("pace", None)              # derived from run.pace_ps
        config = cls(
            task=data.get("task", "binding"),
            ensemble=build(EnsembleSettings, options) if isinstance(options, dict) else None,
            evaluation=data.get("evaluation"),
            evaluation_ligand=data.get("evaluation_ligand"),
            input=build(InputConfig, data.get("input")),
            system=build(SystemSettings, data.get("system")),
            membrane=None if membrane in (None, False) else build(MembraneSettings, membrane),
            funnel=build(AutoFunnelSettings, data.get("funnel")),
            funnel_overrides=dict(data.get("funnel_overrides") or {}),
            metad=build(BiasSettings, metad),
            equilibration=build(EquilibrationSettings, data.get("equilibration")),
            run=build(RunConfig, data.get("run")),
        )
        if base_dir is not None:
            config.resolve_paths(Path(base_dir))
        return config

    def resolve_paths(self, base: Path) -> None:
        """Make input paths absolute, relative to the configuration file."""
        def absolute(value):
            return None if value is None else str((base / value).resolve())
        self.input.protein = absolute(self.input.protein)
        self.evaluation = absolute(self.evaluation)
        self.input.ligand = absolute(self.input.ligand)
        self.input.complex = absolute(self.input.complex)
        self.input.sequence = absolute(self.input.sequence)
        if isinstance(self.input.msa, dict):
            self.input.msa = {str(k): absolute(v) for k, v in self.input.msa.items()}
        elif self.input.msa:
            self.input.msa = absolute(self.input.msa)
        self.system.ligand_xml = [absolute(p) for p in self.system.ligand_xml]
        if self.membrane is not None and self.membrane.patch:
            self.membrane.patch = absolute(self.membrane.patch)

    @classmethod
    def load(cls, path) -> "Config":
        path = Path(path)
        with open(path) as handle:
            return cls.from_dict(yaml.safe_load(handle), base_dir=path.parent)

    def to_dict(self) -> dict:
        data = dataclasses.asdict(self)
        if data["input"]["ligand_residues"] is None:
            del data["input"]["ligand_residues"]
        for key in ("ensemble", "evaluation", "evaluation_ligand"):
            if data[key] is None:
                del data[key]
        if self.task == "binding":
            # Keep old saved presets and benchmark configurations stable.
            del data["task"]
            for key in ("ligand_icode", "sequence", "msa", "pocket_groups"):
                if data["input"][key] is None:
                    del data["input"][key]
        if self.system.ligand_method not in DEFAULT_FORCEFIELD:     # xml: no generator ran
            data["system"]["ligand_forcefield"] = None
        data["system"]["forcefields"] = list(data["system"]["forcefields"])
        data["system"]["ligand_xml"] = list(data["system"]["ligand_xml"])
        data["system"]["keep_hetero"] = list(data["system"]["keep_hetero"])
        data["equilibration"]["release_factors"] = list(data["equilibration"]["release_factors"])
        if data["funnel"]["exit_direction"] is not None:
            data["funnel"]["exit_direction"] = [float(x) for x in data["funnel"]["exit_direction"]]
        return data

    def save(self, path) -> None:
        with open(path, "w") as handle:
            yaml.safe_dump(self.to_dict(), handle, sort_keys=False, default_flow_style=None)
