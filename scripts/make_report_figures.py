"""
make_report_figures.py
======================

Regenerates every figure referenced in REPORT.md (off-screen, no window):

    inputs.png              the four fisheye inputs with ego masks tinted red
    view_<preset>.png       default bowl rendered from the preset viewpoints
    gain_off.png / gain_on.png   close top-down view without / with gain comp.
    blend_map.png           which camera contributes where
    bowl_<variant>.png      effect of bowl shape parameters
    sharp_<value>.png       effect of the blend sharpness on ghosting
    syn_*.png               SynWoodScape: inputs, 3D views and the top-down
                            comparison with the ground-truth BEV image
                            (only if data/synwoodscape exists)

Usage:
    python scripts/make_report_figures.py --dataset data/synthetic --out docs/figures
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from surround_bowl.bev import BevCamera  # noqa: E402
from surround_bowl.config import load_config  # noqa: E402
from surround_bowl.dataset import SurroundDataset  # noqa: E402
from surround_bowl.evaluate import bev_comparison  # noqa: E402
from surround_bowl.main import make_texture_provider  # noqa: E402
from surround_bowl.stitcher import SurroundViewStitcher  # noqa: E402
from surround_bowl.synwoodscape import CAMERA_NAMES, load_camera  # noqa: E402
from surround_bowl.viewer import BowlViewer  # noqa: E402

# Close top-down pose used for seam close-ups: (position, focal point, up).
CLOSE_TOP = ((0.0, 0.0, 16.0), (0.0, 0.0, 0.0), (1.0, 0.0, 0.0))
# Pose looking at the pedestrian cylinder in the front-right overlap.
PEDESTRIAN = ((-2.0, 2.5, 4.5), (4.0, -3.0, 0.5), (0.0, 0.0, 1.0))


def save_input_grid(dataset: SurroundDataset, path: Path) -> None:
    """
    Tile the four input images (2x2) with ego-vehicle masks tinted red.

    Inputs:  dataset - SurroundDataset; path - output PNG.
    Outputs: none (file written).
    """
    tiles = []
    for name, image in dataset.load_frame(0).items():
        tinted = image.copy()
        ego = ~dataset.masks[name]
        tinted[ego] = (0.5 * image[ego] + [110, 0, 0]).astype(np.uint8)
        # cv2.putText draws the camera name onto the tile (in place).
        cv2.putText(tinted, name, (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 255), 3)
        tiles.append(tinted)
    grid = np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:])])
    grid = cv2.resize(grid, (grid.shape[1] // 2, grid.shape[0] // 2), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(path), cv2.cvtColor(grid, cv2.COLOR_RGB2BGR))


def build_viewer(dataset: SurroundDataset, config, window_size=(1200, 800)):
    """
    Create an off-screen viewer for a configuration.

    Inputs:  dataset - SurroundDataset; config - AppConfig;
             window_size - render size in pixels.
    Outputs: (viewer, stitcher).
    """
    stitcher = SurroundViewStitcher(dataset.cameras, dataset.masks, config)
    box = dataset.metadata.get("ego_box")
    vehicle_box = (np.array(box["lo"]), np.array(box["hi"])) if box else None
    viewer = BowlViewer(stitcher.bowl, (config.texture.mesh_u, config.texture.mesh_v),
                        make_texture_provider(dataset, stitcher), dataset.num_frames,
                        dataset.cameras, vehicle_box, off_screen=True, window_size=window_size)
    viewer.help_actor.SetVisibility(False)
    return viewer, stitcher


def snapshot(viewer: BowlViewer, pose, path: Path) -> None:
    """
    Render the viewer from an explicit pose and save it.

    Inputs:  viewer - BowlViewer; pose - (position, focal, up); path - PNG.
    Outputs: none (file written).
    """
    viewer.plotter.camera_position = pose
    viewer.plotter.reset_camera_clipping_range()
    viewer.plotter.render()
    viewer.plotter.screenshot(str(path))


def labelled(image: np.ndarray, text: str) -> np.ndarray:
    """
    Copy of an RGB image with a caption in the top-left corner.

    Inputs:  image - (H, W, 3) uint8 RGB; text - caption.
    Outputs: captioned copy.
    """
    out = image.copy()
    # cv2.putText draws in place: dark outline first, then white text.
    cv2.putText(out, text, (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 0, 0), 6)
    cv2.putText(out, text, (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (255, 255, 255), 2)
    return out


def synwoodscape_figures(dataset_dir: Path, raw_dir: Path, config_path: Path, out: Path, frame: int) -> None:
    """
    Figures for the SynWoodScape experiment.

    Inputs:  dataset_dir - converted dataset (scripts/import_synwoodscape.py).
             raw_dir     - raw download (for the published calibration).
             config_path - bowl configuration for this dataset.
             out         - output folder; frame - frame shown.
    Outputs: none (files written).
    """
    dataset = SurroundDataset(dataset_dir)
    config = load_config(config_path)
    save_input_grid(dataset, out / "syn_inputs.png")

    viewer, stitcher = build_viewer(dataset, config)
    viewer.show_frame(frame)
    for view in ("chase", "oblique", "top"):
        viewer.screenshot(out / f"syn_view_{view}.png", view)
    viewer.close()

    # Top-down floor vs ground-truth BEV, published vs corrected calibration.
    info = dataset.metadata["bev_reference"]
    bev = BevCamera(info["size"], info["fov_deg"], info["height_m"])
    published = [load_camera(raw_dir / "calibration_data" / f"{cid}.json", fix_roll=False)
                 for cid in CAMERA_NAMES]
    # bev_comparison(...) -> (metrics, our top-down, reference, mask)
    m_pub, ours_pub, reference, _ = bev_comparison(
        dataset, SurroundViewStitcher(published, dataset.masks, config), frame, bev)
    m_fix, ours_fix, _, _ = bev_comparison(dataset, stitcher, frame, bev)
    # Crop to the central +-8 m around the vehicle, where the bowl floor lies.
    half = int(8.0 * bev.focal / bev.height_m)
    crop = slice(bev.size // 2 - half, bev.size // 2 + half)
    panels = [labelled(ours_pub[crop, crop], f"published calib. NCC {m_pub['gradient_ncc']:.2f}"),
              labelled(ours_fix[crop, crop], f"corrected calib. NCC {m_fix['gradient_ncc']:.2f}"),
              labelled(reference[crop, crop], "ground-truth BEV")]
    strip = cv2.resize(np.hstack(panels), (1800, 600), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(out / "syn_bev_compare.png"), cv2.cvtColor(strip, cv2.COLOR_RGB2BGR))


def main():
    """
    Render all report figures.

    Inputs:  none (command-line arguments).
    Outputs: none.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("--dataset", type=Path, default=Path("data/synthetic"))
    parser.add_argument("--config", type=Path, default=Path("config/default.json"))
    parser.add_argument("--out", type=Path, default=Path("docs/figures"))
    parser.add_argument("--synwoodscape", type=Path, default=Path("data/synwoodscape"))
    parser.add_argument("--synwoodscape-raw", type=Path, default=Path("data/synwoodscape_raw"))
    parser.add_argument("--synwoodscape-config", type=Path, default=Path("config/synwoodscape.json"))
    parser.add_argument("--synwoodscape-frame", type=int, default=5)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    dataset = SurroundDataset(args.dataset)

    save_input_grid(dataset, args.out / "inputs.png")

    # Default configuration: preset views, gain on/off, blend map.
    viewer, _ = build_viewer(dataset, load_config(args.config))
    for view in ("top", "chase", "oblique", "front"):
        viewer.screenshot(args.out / f"view_{view}.png", view)
    viewer.photometric = False
    viewer.refresh_texture()
    snapshot(viewer, CLOSE_TOP, args.out / "gain_off.png")
    viewer.photometric = True
    viewer.refresh_texture()
    snapshot(viewer, CLOSE_TOP, args.out / "gain_on.png")
    viewer.blend_debug = True
    viewer.refresh_texture()
    viewer.screenshot(args.out / "blend_map.png", "top")
    viewer.close()

    # Bowl-shape variants (chase view).
    variants = {
        "small_flat": {"flat_radius": 2.5},
        "large_flat": {"flat_radius": 9.0},
        "low_wall": {"wall_height": 1.5},
        "steep_wall": {"curvature": 4.0, "wall_extent": 4.0},
    }
    for name, bowl_overrides in variants.items():
        viewer, _ = build_viewer(dataset, load_config(args.config, {"bowl": bowl_overrides}))
        viewer.screenshot(args.out / f"bowl_{name}.png", "chase")
        viewer.close()

    # Blend sharpness variants around the pedestrian in the front-right overlap.
    for sharpness in (1.0, 4.0, 32.0):
        viewer, _ = build_viewer(dataset, load_config(args.config, {"blend": {"sharpness": sharpness}}),
                                 window_size=(800, 600))
        snapshot(viewer, PEDESTRIAN, args.out / f"sharp_{int(sharpness)}.png")
        viewer.close()

    if (args.synwoodscape / "calibration.json").exists() and args.synwoodscape_raw.exists():
        synwoodscape_figures(args.synwoodscape, args.synwoodscape_raw, args.synwoodscape_config,
                             args.out, args.synwoodscape_frame)
    print(f"Figures written to {args.out.resolve()}")


if __name__ == "__main__":
    main()
