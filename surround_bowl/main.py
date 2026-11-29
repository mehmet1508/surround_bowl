"""
main.py
=======

Application entry point: four fisheye images in, interactive 3D bowl out.

Pipeline:
    SurroundDataset  -> calibrated cameras, ego masks, synchronised frames
    load_config      -> bowl / blending / texture parameters
    SurroundViewStitcher (one-off LUT + weight pre-computation, per-frame
                          remap + gain compensation + blending)
    BowlViewer       -> interactive PyVista window, or off-screen screenshots

Examples:
    python -m surround_bowl.main --dataset data/synthetic
    python -m surround_bowl.main --dataset data/synthetic --wall-height 3 --flat-radius 4
    python -m surround_bowl.main --dataset data/synthetic --screenshots out/ --views top chase
"""

import argparse
from pathlib import Path

import cv2
import numpy as np

from surround_bowl.config import load_config
from surround_bowl.dataset import SurroundDataset
from surround_bowl.stitcher import SurroundViewStitcher
from surround_bowl.viewer import VIEW_PRESETS, BowlViewer

_DEFAULT_CONFIG = Path(__file__).resolve().parent.parent / "config" / "default.json"


def parse_args():
    """
    Parse command-line arguments.

    Inputs:  none (reads sys.argv).
    Outputs: argparse.Namespace.
    """
    parser = argparse.ArgumentParser(description="Surround-view 3D bowl reconstruction viewer.")
    parser.add_argument("--dataset", type=Path, default=Path("data/synthetic"))
    parser.add_argument("--config", type=Path, default=_DEFAULT_CONFIG if _DEFAULT_CONFIG.exists() else None)
    parser.add_argument("--frame", type=int, default=0, help="initial frame index")

    bowl = parser.add_argument_group("bowl shape (overrides the config file)")
    bowl.add_argument("--flat-radius", type=float)
    bowl.add_argument("--wall-extent", type=float)
    bowl.add_argument("--wall-height", type=float)
    bowl.add_argument("--curvature", type=float)
    bowl.add_argument("--aspect-y", type=float)

    blend = parser.add_argument_group("blending (overrides the config file)")
    blend.add_argument("--feather-px", type=float)
    blend.add_argument("--sharpness", type=float)
    blend.add_argument("--no-photometric", action="store_true", help="disable gain compensation")

    out = parser.add_argument_group("non-interactive output")
    out.add_argument("--screenshots", type=Path, help="render preset views off-screen into this folder")
    out.add_argument("--views", nargs="+", default=list(VIEW_PRESETS), choices=list(VIEW_PRESETS))
    out.add_argument("--save-texture", type=Path, help="write the bowl texture PNG of --frame")
    return parser.parse_args()


def config_from_args(args):
    """
    Merge the config file with command-line overrides.

    Inputs:  args - parsed arguments.
    Outputs: AppConfig.
    """
    overrides = {
        "bowl": {"flat_radius": args.flat_radius, "wall_extent": args.wall_extent,
                 "wall_height": args.wall_height, "curvature": args.curvature,
                 "aspect_y": args.aspect_y},
        "blend": {"feather_px": args.feather_px, "sharpness": args.sharpness,
                  "photometric": False if args.no_photometric else None},
    }
    # load_config(path, overrides) -> AppConfig (defaults < file < overrides).
    return load_config(args.config, overrides)


def make_texture_provider(dataset: SurroundDataset, stitcher: SurroundViewStitcher):
    """
    Build the callable that feeds textures to the viewer, with caching.

    Inputs:  dataset  - SurroundDataset.
             stitcher - initialised SurroundViewStitcher.
    Outputs: function (frame, photometric, blend_debug) -> (texture, status).
    """
    cache = {}
    blend_map = None

    def provider(frame: int, photometric: bool, blend_debug: bool):
        nonlocal blend_map
        if blend_debug:
            if blend_map is None:
                blend_map = stitcher.blend_visualisation()
            return blend_map, f"frame {frame + 1}/{dataset.num_frames} | blend-weight map"
        key = (frame, photometric)
        if key not in cache:
            # SurroundDataset.load_frame(i) -> {camera: RGB image};
            # SurroundViewStitcher.stitch(images) -> StitchResult.
            result = stitcher.stitch(dataset.load_frame(frame), photometric=photometric)
            gains = " ".join(f"{cam.name}:{g.mean():.2f}" for cam, g in zip(stitcher.cameras, result.gains))
            status = (f"frame {frame + 1}/{dataset.num_frames} | gain comp. "
                      f"{'ON' if photometric else 'OFF'} ({gains}) | stitch {result.seconds * 1000:.0f} ms")
            cache[key] = (result.texture, status)
        return cache[key]

    return provider


def main():
    """
    Run the application.

    Inputs:  none (command-line arguments).
    Outputs: none.
    """
    args = parse_args()
    config = config_from_args(args)
    dataset = SurroundDataset(args.dataset)
    print(f"Dataset: {dataset.root} | cameras: {[c.name for c in dataset.cameras]} | "
          f"frames: {dataset.num_frames}")
    print(f"Bowl: {config.bowl}")
    print(f"Blend: {config.blend}")

    stitcher = SurroundViewStitcher(dataset.cameras, dataset.masks, config)
    print(f"Pre-computation (LUTs + weights): {stitcher.setup_seconds:.2f} s, "
          f"texture {config.texture.width}x{config.texture.height}")
    provider = make_texture_provider(dataset, stitcher)

    if args.save_texture:
        texture, status = provider(args.frame, config.blend.photometric, False)
        args.save_texture.parent.mkdir(parents=True, exist_ok=True)
        # cv2.imwrite expects BGR order.
        cv2.imwrite(str(args.save_texture), cv2.cvtColor(texture, cv2.COLOR_RGB2BGR))
        print(f"Texture written: {args.save_texture} ({status})")

    box = dataset.metadata.get("ego_box")
    vehicle_box = (np.array(box["lo"]), np.array(box["hi"])) if box else None
    viewer = BowlViewer(stitcher.bowl, (config.texture.mesh_u, config.texture.mesh_v), provider,
                        dataset.num_frames, dataset.cameras, vehicle_box,
                        off_screen=args.screenshots is not None)
    viewer.photometric = config.blend.photometric
    viewer.show_frame(args.frame)

    if args.screenshots:
        args.screenshots.mkdir(parents=True, exist_ok=True)
        for view in args.views:
            viewer.screenshot(args.screenshots / f"view_{view}.png", view)
            print(f"Screenshot: {args.screenshots / f'view_{view}.png'}")
        viewer.close()
    else:
        viewer.run()


if __name__ == "__main__":
    main()
