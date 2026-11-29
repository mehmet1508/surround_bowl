"""
surround_bowl package
=====================

Surround-view 3D reconstruction from four fisheye cameras (front, rear, left,
right) using the 3D bowl projection method.

Module map (each module is a black box with a small public API):

    geometry.py        Rotation helpers and frame conventions.
    camera_model.py    Fisheye cameras: Kannala-Brandt and WoodScape radial_poly.
    dataset.py         Loading calibration, ego-vehicle masks and image frames.
    config.py          Typed configuration (bowl, blending, texture, viewer).
    bowl.py            Parametric bowl surface: mesh + dense texel grid.
    bev.py             Top-down reference camera and floor rendering.
    projection_lut.py  Bowl texel -> camera pixel look-up tables.
    blending.py        Per-camera blend weights for seam hiding.
    photometric.py     Exposure / gain compensation across cameras.
    stitcher.py        Orchestrates LUTs, weights and gains into a bowl texture.
    viewer.py          Interactive PyVista viewer for the textured bowl.
    main.py            Command-line entry point of the application.
    evaluate.py        Quantitative seam / registration / BEV metrics.
    synwoodscape.py    SynWoodScape calibration conversion and ego masks.
    extrinsic_refinement.py  Extrinsic fine-tuning against a BEV reference.
    synthetic/         Ray-traced synthetic 4-camera dataset generator.
"""
