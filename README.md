# surround_bowl — 3D bowl surround view from four fisheye cameras

Takes four synchronised fisheye images (front, rear, left, right) plus their
calibration and renders an interactive 3D reconstruction of the surroundings
using **bowl projection**: a flat ground disc that curves up into walls,
textured by projecting every bowl point into the cameras.

See [REPORT.md](REPORT.md) for design decisions, parameters, results and limitations.

## Setup

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
```

## 1. Generate the synthetic dataset (≈2–3 min for 8 frames, 4 processes)

```bash
.venv/bin/python -m surround_bowl.synthetic.generate_dataset --out data/synthetic --frames 8 --step 0.75
```

Use `--ideal` to turn off the simulated exposure differences, vignetting and noise.

## 2. Run the viewer

```bash
.venv/bin/python -m surround_bowl.main --dataset data/synthetic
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
and can be overridden on the command line:

```bash
.venv/bin/python -m surround_bowl.main --flat-radius 4 --wall-height 3 --curvature 3 --sharpness 8
```

Headless rendering: `--screenshots out/ --views top chase` writes PNGs instead of opening a window;
`--save-texture out/tex.png` writes the bowl texture itself.

## Data

`data/` is not in the repository. Either unpack the shared data archive in the
repository root (it creates `data/synthetic` and `data/synwoodscape`), or
create the data yourself with the commands in step 1 and in the SynWoodScape
section below.

## SynWoodScape (CARLA version of WoodScape)

**Licence:** the SynWoodScape data belong to Université de Rouen Normandie and
ESIGELEC. Any use requires an ad hoc contract
(drv.pole-valorisation@univ-rouen.fr).

The 43.7 GB archive does not need to be downloaded in full. The script reads
only the ZIP's table of contents and the files it needs, using HTTP range
requests: about 12 MB per sample.

```bash
.venv/bin/python -I scripts/fetch_synwoodscape.py --list                 # archive structure only (~7 MB)
.venv/bin/python -I scripts/fetch_synwoodscape.py --samples 20           # images + labels + calibration
.venv/bin/python scripts/import_synwoodscape.py --refine                 # -> data/synwoodscape (hard links)
.venv/bin/python -m surround_bowl.main --dataset data/synwoodscape --config config/synwoodscape.json
```

The importer fixes two errors in the published calibration (the roll sign,
and the mirror cameras' translation axis order), then checks and fine-tunes
the result against the ground-truth BEV images. See REPORT.md section 8.

## 3. Evaluate and test

```bash
.venv/bin/python -m surround_bowl.evaluate --dataset data/synthetic --out out/metrics.json
.venv/bin/python -m pytest
.venv/bin/python scripts/make_report_figures.py      # regenerates docs/figures
```

## Using your own rig

Write `calibration.json` in the format produced by `FisheyeCamera.to_dict`
(Kannala-Brandt intrinsics `fx, fy, cx, cy, k[4], fov_deg`; camera-to-vehicle
rotation and position in a vehicle frame with x forward, y left, z up), put the
images in `frames/<camera>/<index>.png` and optional ego-body masks in
`masks/<camera>.png` (255 = scene, 0 = own car).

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
  synwoodscape.py    SynWoodScape calibration conversion, ego masks
  extrinsic_refinement.py  lane-marking chamfer alignment against a BEV image
  synthetic/         ray-traced dataset generator (scene, textures, rig)
tests/               pytest unit + integration tests
scripts/             SynWoodScape fetch/import, report figure generation
```
