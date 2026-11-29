"""
config.py
=========

Typed configuration for the surround-view pipeline.

All tunable parameters live here as dataclasses so that every module receives
explicit, documented settings instead of magic numbers. A configuration can be
loaded from a JSON file (see ``config/default.json``) and individual values can
be overridden from the command line.
"""

import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path


@dataclass
class BowlParams:
    """
    Shape of the parametric bowl surface (all lengths in metres).

    flat_radius  - radius of the flat ground disc along the vehicle x axis.
    wall_extent  - horizontal distance from the flat edge to the bowl rim.
    wall_height  - height of the rim above the ground.
    curvature    - exponent p of the wall profile z = H * (d / W)^p. p = 1 is a
                   cone, p = 2 a parabola (C1-continuous with the floor), larger
                   values keep the floor flat longer and rise more steeply.
    aspect_y     - ellipse ratio (lateral / longitudinal) of the bowl footprint;
                   < 1 suits the elongated shape of a car.
    """

    flat_radius: float = 5.0
    wall_extent: float = 7.0
    wall_height: float = 5.0
    curvature: float = 2.0
    aspect_y: float = 0.8


@dataclass
class BlendParams:
    """
    Seam blending and photometric settings.

    feather_px    - width (pixels) of the soft ramp at image/mask borders.
    sharpness     - exponent applied to the angular preference term; larger
                    values give narrower overlap bands (less ghosting, more
                    visible seams), smaller values give wider, softer blends.
    photometric   - enable per-camera RGB gain compensation.
    gain_prior    - strength of the prior pulling gains towards 1.0.
    """

    feather_px: float = 40.0
    sharpness: float = 4.0
    photometric: bool = True
    gain_prior: float = 0.05


@dataclass
class TextureParams:
    """
    Resolution of the bowl texture (the dense texel grid sampled from cameras).

    width   - angular resolution (texels around the bowl).
    height  - radial resolution (texels from the centre to the rim).
    mesh_u  - number of mesh vertices around the bowl (render geometry).
    mesh_v  - number of mesh vertices from centre to rim.
    """

    width: int = 4096
    height: int = 1024
    mesh_u: int = 256
    mesh_v: int = 128


@dataclass
class AppConfig:
    """
    Top-level configuration bundle.
    """

    bowl: BowlParams = field(default_factory=BowlParams)
    blend: BlendParams = field(default_factory=BlendParams)
    texture: TextureParams = field(default_factory=TextureParams)

    def to_dict(self) -> dict:
        """
        Convert the configuration into nested dictionaries.

        Inputs:  none.
        Outputs: dict with "bowl", "blend" and "texture" sections.
        """
        return asdict(self)


def _update_dataclass(instance, values: dict) -> None:
    """
    Copy known keys from a dictionary into a dataclass instance.

    Inputs:  instance - dataclass object to modify in place.
             values   - dictionary of new values (unknown keys raise).
    Outputs: none.
    """
    known = {f.name: f.type for f in fields(instance)}
    for key, value in values.items():
        if key not in known:
            raise KeyError(f"Unknown config key '{key}' for {type(instance).__name__}")
        current = getattr(instance, key)
        # Cast to the type of the default so JSON ints work for float fields.
        setattr(instance, key, type(current)(value))


def load_config(path=None, overrides: dict = None) -> AppConfig:
    """
    Build an AppConfig from defaults, an optional JSON file and overrides.

    Inputs:  path      - optional path to a JSON file with any subset of the
                         sections {"bowl", "blend", "texture"}.
             overrides - optional {"section": {"key": value}} applied last;
                         None values are ignored (unset CLI flags).
    Outputs: AppConfig instance.
    """
    config = AppConfig()
    sections = {"bowl": config.bowl, "blend": config.blend, "texture": config.texture}

    if path is not None:
        with open(Path(path), "r", encoding="utf-8") as handle:
            data = json.load(handle)
        for name, values in data.items():
            _update_dataclass(sections[name], values)

    for name, values in (overrides or {}).items():
        _update_dataclass(sections[name], {k: v for k, v in values.items() if v is not None})
    return config
