"""
surround_bowl package
=====================

Surround-view 3D reconstruction from four cameras (front, rear, left, right)
using the 3D bowl projection method. The image pipeline expects calibrated
fisheye stills; ``video.py`` also stitches ordinary non-fisheye video files.

Module map (each module is a black box with a small public API):

    geometry.py        Rotation helpers and frame conventions.
    camera_model.py    Kannala-Brandt, WoodScape radial_poly, and pinhole cameras.
    dataset.py         Loading calibration, ego-vehicle masks and image frames.
    config.py          Typed configuration (bowl, blending, texture, viewer).
    bowl.py            Parametric bowl surface: mesh + dense texel grid.
    bev.py             Top-down reference camera and floor rendering.
    projection_lut.py  Bowl texel -> camera pixel look-up tables.
    blending.py        Per-camera blend weights for seam hiding.
    photometric.py     Exposure / gain compensation across cameras.
    stitcher.py        Orchestrates LUTs, weights and gains into a bowl texture.
    viewer.py          Interactive PyVista viewer for the textured bowl.
    main.py            Command-line entry point for calibrated fisheye stills.
    video.py           Four ordinary videos in, one surround video out.
    evaluate.py        Quantitative seam / registration / BEV metrics.

Datasets are not generated or downloaded by this package; it reads ready-made
datasets in the layout documented in dataset.py.
"""
