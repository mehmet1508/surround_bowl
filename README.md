# surround_bowl — 3D bowl surround view from four fisheye cameras

Takes four synchronised fisheye images (front, rear, left, right) plus their
calibration and renders an interactive 3D reconstruction of the surroundings
using **bowl projection**: a flat ground disc that curves up into walls,
textured by projecting every bowl point into the cameras.

* [docs/CALISMA_RAPORU.md](docs/CALISMA_RAPORU.md): a Turkish study guide that
  explains each method step by step, with the code.
* [REPORT.md](REPORT.md): the development report, with design decisions,
  parameters, results and limitations.

## Setup

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
```

## 1. Data

`data/` is not in the repository, and this repository contains no code that
generates or downloads data. Unpack the shared data archive
(`surround_bowl_data.zip`) in the repository root. It creates:

| folder | content |
|---|---|
| `data/synthetic` | 8 frames of a ray-traced parking lot, with exact calibration and known per-camera exposure gains |
| `data/synwoodscape` | 20 SynWoodScape samples (CARLA), with corrected calibration and ground-truth bird's-eye views |
| `data/avm_slam` | 12 frames of a **real** underground car park (AVM-SLAM dataset), with the dataset's own stitched BEV images as reference |

**SynWoodScape licence:** the data belong to Université de Rouen Normandie and
ESIGELEC. Any use requires an ad hoc contract
(drv.pole-valorisation@univ-rouen.fr).

The data-preparation code (synthetic generator, SynWoodScape download and
calibration import) was removed from the working tree. It is still in the git
history at commit `8042b71`, and how it worked is described in REPORT.md
sections 2 and 8.

## 2. Run the viewer

```bash
.venv/bin/python -m surround_bowl.main --dataset data/synthetic
.venv/bin/python -m surround_bowl.main --dataset data/synwoodscape --config config/synwoodscape.json
.venv/bin/python -m surround_bowl.main --dataset data/avm_slam --config config/avm_slam.json
```

| Input | Action |
|---|---|
| left-drag / wheel / shift-drag | orbit / zoom / pan |
| `1`…`6` | top-down, chase, front, left, right, oblique |
| `→` / `←` | next / previous frame |
| `g` | gain (exposure) compensation on/off |
| `o` | blend-weight map (red front, blue rear, green left, yellow right) |
| `m` / `c` / `h` | mesh wireframe / car + camera markers / help text |
| `q` | quit |

Bowl and blending parameters live in [config/default.json](config/default.json)
and [config/synwoodscape.json](config/synwoodscape.json). They can be
overridden on the command line:

```bash
.venv/bin/python -m surround_bowl.main --flat-radius 4 --wall-height 3 --curvature 3 --sharpness 8
```

Headless rendering: `--screenshots out/ --views top chase` writes PNGs instead of opening a window;
`--save-texture out/tex.png` writes the bowl texture itself.

## 3. Evaluate and test

```bash
.venv/bin/python -m surround_bowl.evaluate --dataset data/synthetic --out out/metrics.json
.venv/bin/python -m surround_bowl.evaluate --dataset data/synwoodscape --config config/synwoodscape.json
.venv/bin/python -m pytest                            # uses the small fixture in tests/fixtures, no data needed
.venv/bin/python scripts/make_report_figures.py      # regenerates docs/figures
```

## Using your own rig

A dataset is a folder with:

* `calibration.json` in the format produced by `FisheyeCamera.to_dict`.
  Supported models are Kannala-Brandt (`fx, fy, cx, cy, k[4]`) and WoodScape
  `radial_poly` (`coeffs[4], cx, cy, aspect`). Extrinsics are the
  camera-to-vehicle rotation and position, in a vehicle frame with x forward,
  y left, z up.
* `frames/<camera>/<index>.png` (or `.jpg`): the synchronised images.
* Optionally, `masks/<camera>.png` (ego-body masks, 255 = scene, 0 = own car)
  and `reference/bev/<index>.png` (ground-truth top-down views).

## Layout

```
surround_bowl/
  geometry.py        frame conventions, rotations
  camera_model.py    fisheye models: Kannala-Brandt + WoodScape radial_poly
  dataset.py         calibration / masks / frames loading
  config.py          typed parameters (bowl, blend, texture)
  bowl.py            parametric bowl: render mesh + dense texel grid
  bev.py             top-down reference camera, floor rendering for comparison
  projection_lut.py  texel -> pixel look-up tables (cv2.remap)
  blending.py        feathered, angle-weighted blend weights
  photometric.py     per-camera RGB gain compensation
  stitcher.py        LUTs + weights + gains -> bowl texture
  viewer.py          interactive PyVista viewer
  main.py            application entry point
  evaluate.py        seam / registration / gain / BEV ground-truth metrics
tests/               pytest unit + integration tests (+ a 470 KB fixture dataset)
scripts/             report figure generation
docs/                study guide (Turkish) and figures
```
