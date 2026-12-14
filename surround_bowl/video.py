"""
video.py
========

Surround video from four ordinary (non-fisheye) camera recordings.

The bowl pipeline projects every surface point into the cameras, so it can
run on rectilinear lenses once those lenses are described as pinhole cameras.
Measured intrinsics and extrinsics are rarely available for handheld footage,
so this module can also build an approximate rig: four cameras standing on a
cross, each aimed outward and tilted down by a chosen angle, with a chosen
horizontal field of view.

Frames are read one at a time and aligned on a shared clock that starts at
the first frame of every file. Each instant is stitched into a bowl texture.
Two videos are produced when 3D rendering is available:

* the path passed as ``output`` — a moving view of the textured bowl
  (the chase view by default);
* ``<output stem>_top`` — the flat floor seen from above.

When 3D rendering cannot start, ``output`` itself is the top-down video.
The assumed (or loaded) rig is written beside the video as
``<stem>_calibration.json``, and the first output frame as ``<stem>_preview.png``.

Example:
    python -m surround_bowl.video \\
        --front front.mp4 --rear rear.mp4 --left left.mp4 --right right.mp4 \\
        --output out/surround.mp4
"""

import argparse
import math
import shutil
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np

from surround_bowl.bev import BevCamera, render_floor_view
from surround_bowl.camera_model import PinholeCamera, camera_from_dict
from surround_bowl.config import AppConfig, load_config
from surround_bowl.dataset import CAMERA_ORDER, load_calibration, save_calibration
from surround_bowl.geometry import mount_angles_from_rotation
from surround_bowl.stitcher import SurroundViewStitcher

# Same names as viewer.VIEW_PRESETS. Duplicated so this module can parse
# arguments without importing the 3D viewer.
VIEW_NAMES = ("top", "chase", "front", "left", "right", "oblique")

_VIDEO_SUFFIXES = (".mp4", ".mov", ".m4v", ".avi", ".mkv", ".webm")
_NAME_ALIASES = {
    "front": ("front",),
    "rear": ("rear", "back"),
    "left": ("left",),
    "right": ("right",),
}
# (x sign, y sign, yaw degrees) in the vehicle frame: x forward, y left, z up.
_LAYOUT = {
    "front": (1.0, 0.0, 0.0),
    "rear": (-1.0, 0.0, 180.0),
    "left": (0.0, 1.0, 90.0),
    "right": (0.0, -1.0, -90.0),
}
_DEFAULT_CONFIG = Path(__file__).resolve().parent.parent / "config" / "amateur_video.json"


def _per_camera(value, label: str) -> dict:
    """
    Broadcast a scalar, or a mapping, onto the four camera names.

    Inputs:  value - float, or dict with a key per CAMERA_ORDER name.
             label - parameter name used in the error message.
    Outputs: dict camera name -> float.
    """
    if isinstance(value, (int, float)):
        return {name: float(value) for name in CAMERA_ORDER}
    if isinstance(value, dict):
        missing = [name for name in CAMERA_ORDER if name not in value]
        if missing:
            raise ValueError(f"{label} is missing cameras: {', '.join(missing)}")
        return {name: float(value[name]) for name in CAMERA_ORDER}
    raise TypeError(f"{label} must be a number or one value per camera")


def approximate_pinhole_rig(sizes: dict, hfov_deg, pitch_deg, height_m: float, span_m: float) -> list:
    """
    Four pinhole cameras on a cross, aimed outward.

    Inputs:  sizes     - dict camera name -> (width, height) in pixels.
             hfov_deg  - horizontal field of view in degrees (scalar or per camera).
             pitch_deg - downward tilt in degrees (scalar or per camera).
             height_m  - camera height above the ground, metres.
             span_m    - horizontal distance from the rig centre to each camera.
    Outputs: list of PinholeCamera in CAMERA_ORDER.
    """
    if height_m <= 0:
        raise ValueError("camera height must be positive (metres above the ground)")
    if span_m < 0:
        raise ValueError("span must be zero or positive")
    hfov = _per_camera(hfov_deg, "hfov")
    pitch = _per_camera(pitch_deg, "pitch")
    cameras = []
    for name in CAMERA_ORDER:
        width, height = sizes[name]
        sign_x, sign_y, yaw = _LAYOUT[name]
        position = (sign_x * float(span_m), sign_y * float(span_m), float(height_m))
        cameras.append(PinholeCamera.from_horizontal_fov(
            name, int(width), int(height), hfov[name], yaw, pitch[name], position))
    return cameras


def adapt_camera(camera, width: int, height: int):
    """
    Scale a calibration so its pixel units match a video frame.

    Inputs:  camera         - calibrated camera.
             width, height  - frame size of the video, in pixels.
    Outputs: camera whose image size is (width, height). Focal length and
             principal point scale with the frame; the field-of-view angle
             is unchanged. Aspect ratios that differ by more than 2% raise
             ValueError, because a rotation or a crop cannot be expressed as
             a uniform scale.
    """
    width, height = int(width), int(height)
    if camera.width == width and camera.height == height:
        return camera
    scale_x = width / camera.width
    scale_y = height / camera.height
    if abs(scale_x - scale_y) > 0.02 * max(scale_x, scale_y):
        raise ValueError(
            f"{camera.name} video is {width}x{height} but the calibration image is "
            f"{camera.width}x{camera.height}. Those aspect ratios do not match, so the "
            f"frames cannot be scaled onto that calibration. Rotate or resize the video "
            f"to the calibration size.")
    data = camera.to_dict()
    intrinsics = data["intrinsics"]
    intrinsics["cx"] = float(intrinsics["cx"]) * scale_x
    intrinsics["cy"] = float(intrinsics["cy"]) * scale_y
    if "fx" in intrinsics:
        intrinsics["fx"] = float(intrinsics["fx"]) * scale_x
        intrinsics["fy"] = float(intrinsics["fy"]) * scale_y
    if "coeffs" in intrinsics:
        scale = 0.5 * (scale_x + scale_y)
        intrinsics["coeffs"] = [float(coeff) * scale for coeff in intrinsics["coeffs"]]
    data["image_size"] = [width, height]
    print(f"  {camera.name}: scaled calibration from {camera.width}x{camera.height} "
          f"to {width}x{height}", flush=True)
    return camera_from_dict(data)


def find_video(folder: Path, name: str):
    """
    Video file for one camera inside a directory.

    ``rear`` also matches a file named ``back``. The search is case-insensitive.

    Inputs:  folder - directory to search; name - camera name in CAMERA_ORDER.
    Outputs: Path, or None when no file matches.
    """
    folder = Path(folder)
    if not folder.is_dir():
        return None
    aliases = _NAME_ALIASES[name]
    for alias in aliases:
        for suffix in _VIDEO_SUFFIXES:
            candidate = folder / f"{alias}{suffix}"
            if candidate.is_file():
                return candidate
    wanted = set(aliases)
    for path in sorted(folder.iterdir()):
        if path.is_file() and path.suffix.lower() in _VIDEO_SUFFIXES and path.stem.lower() in wanted:
            return path
    return None


def _as_bgr(frame: np.ndarray) -> np.ndarray:
    """
    Three-channel BGR image, accepting gray and BGRA frames.

    Inputs:  frame - array from cv2.VideoCapture.read.
    Outputs: (H, W, 3) uint8 BGR array.
    """
    if frame.ndim == 2:
        return cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    if frame.shape[2] == 4:
        return cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
    return frame


class FrameSequencer:
    """
    Forward-only reader that serves the frame covering a timestamp.

    Frame ``i`` of a stream at ``fps`` covers the half-open interval
    ``[i / fps, (i + 1) / fps)``. ``image_at`` only moves forward.
    """

    def __init__(self, name: str, cap, fps: float, frame_count: int, first_bgr: np.ndarray, path):
        """
        Inputs:  name        - camera name.
                 cap         - object with read() and release(), already advanced
                               past ``first_bgr``.
                 fps         - frames per second, used as the clock.
                 frame_count - total frames reported by the container, or 0.
                 first_bgr   - first decoded frame, BGR.
                 path        - source path, for messages.
        Outputs: none.
        """
        self.name = name
        self.cap = cap
        self.fps = float(fps)
        self.frame_count = int(frame_count)
        self.path = Path(path)
        self.index = -1
        self.image = None
        self.width = 0
        self.height = 0
        self._accept(first_bgr)

    def _accept(self, bgr: np.ndarray) -> None:
        """
        Store one decoded frame as RGB and advance the index.

        Inputs:  bgr - BGR image.
        Outputs: none.
        """
        rgb = cv2.cvtColor(_as_bgr(bgr), cv2.COLOR_BGR2RGB)
        self.index += 1
        self.image = rgb
        if self.index == 0:
            self.height, self.width = rgb.shape[:2]

    def _read_next(self) -> bool:
        """
        Decode the following frame.

        Inputs:  none.
        Outputs: True when a frame was stored.
        """
        ok, bgr = self.cap.read()
        if not ok or bgr is None:
            return False
        self._accept(bgr)
        return True

    def image_at(self, timestamp: float):
        """
        Frame whose time interval contains ``timestamp``.

        Inputs:  timestamp - seconds from the start of this file.
        Outputs: (H, W, 3) uint8 RGB, or None once the timestamp is past the
                 end of the file.
        """
        if self.image is None:
            return None
        while timestamp >= (self.index + 1) / self.fps - 1e-9:
            if self.frame_count > 0 and self.index + 1 >= self.frame_count:
                return None
            if not self._read_next():
                return None
        return self.image

    def close(self) -> None:
        """
        Release the decoder.

        Inputs:  none.
        Outputs: none.
        """
        release = getattr(self.cap, "release", None)
        if release is not None:
            release()


def open_sequence(name: str, path) -> FrameSequencer:
    """
    Open one video and decode its first frame.

    Inputs:  name - camera name; path - video file.
    Outputs: FrameSequencer positioned on frame 0.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"No {name} video at {path}")
    cap = cv2.VideoCapture(str(path))
    if hasattr(cv2, "CAP_PROP_ORIENTATION_AUTO"):
        cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
    if not cap.isOpened():
        cap.release()
        raise FileNotFoundError(f"Cannot open video: {path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    if fps < 1.0:
        fps = 30.0
    frame_count = int(round(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0))
    ok, bgr = cap.read()
    if not ok or bgr is None:
        cap.release()
        raise RuntimeError(f"Video has no readable frames: {path}")
    return FrameSequencer(name, cap, fps, frame_count, bgr, path)


def open_sequences(paths: dict) -> list:
    """
    Open the four camera videos.

    Inputs:  paths - dict camera name -> video path.
    Outputs: list of FrameSequencer in CAMERA_ORDER.
    """
    sequences = []
    try:
        for name in CAMERA_ORDER:
            sequences.append(open_sequence(name, paths[name]))
    except Exception:
        for sequence in sequences:
            sequence.close()
        raise
    return sequences


def frame_budget(sequences: list, output_fps: float, max_frames):
    """
    How many output frames the shortest video can support.

    Inputs:  sequences   - open FrameSequencers.
             output_fps  - requested output frame rate.
             max_frames  - optional cap.
    Outputs: integer frame count, or None when a container did not report
             how many frames it holds (the reader then stops at end of file).
    """
    if any(sequence.frame_count <= 0 for sequence in sequences):
        return None if max_frames is None else int(max_frames)
    duration = min(sequence.frame_count / sequence.fps for sequence in sequences)
    count = int(math.floor(duration * float(output_fps) + 1e-6))
    if max_frames is not None:
        count = min(count, int(max_frames))
    return count


def _read_synced(sequences: list, timestamp: float):
    """
    One RGB frame per camera at the same timestamp.

    Inputs:  sequences  - open FrameSequencers.
             timestamp  - seconds from the shared start.
    Outputs: dict camera name -> RGB image, or None when any video has ended.
    """
    images = {}
    for sequence in sequences:
        image = sequence.image_at(timestamp)
        if image is None:
            return None
        if image.shape[1] != sequence.width or image.shape[0] != sequence.height:
            raise ValueError(
                f"{sequence.name} changed size mid-video "
                f"(frame {sequence.index} is {image.shape[1]}x{image.shape[0]}, "
                f"the first frame is {sequence.width}x{sequence.height})")
        images[sequence.name] = image
    return images


def _even(image: np.ndarray) -> np.ndarray:
    """
    Crop one row or column so both sides are even, as video codecs require.

    Inputs:  image - (H, W, 3) array.
    Outputs: view cropped to an even size of at least 2x2.
    """
    height, width = image.shape[:2]
    height -= height % 2
    width -= width % 2
    if height < 2 or width < 2:
        raise ValueError(f"frame is too small to encode ({image.shape[1]}x{image.shape[0]})")
    return np.ascontiguousarray(image[:height, :width])


def _open_writer(path: Path, fps: float, size: tuple):
    """
    Open an OpenCV video writer, trying the codecs that match the suffix.

    Inputs:  path - destination file (.mp4 or .avi).
             fps  - frames per second.
             size - (width, height), both even.
    Outputs: cv2.VideoWriter.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    width, height = size
    if width % 2 or height % 2 or width < 2 or height < 2:
        raise ValueError(f"encoder size must be even and at least 2x2, got {width}x{height}")
    codecs = ("MJPG", "XVID") if path.suffix.lower() == ".avi" else ("mp4v", "avc1")
    for name in codecs:
        if path.exists():
            path.unlink()
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*name), float(fps), size)
        if writer.isOpened():
            return writer
        writer.release()
    raise RuntimeError(f"Could not create {path}. OpenCV failed to open codecs {codecs}.")


def transcode_for_playback(path) -> None:
    """
    Rewrite an MPEG-4 video as H.264 so players such as QuickTime show the picture.

    OpenCV's ``mp4v`` files decode correctly, but QuickTime displays them as a
    solid green frame. When ``ffmpeg`` is available the file is replaced in place.

    Inputs:  path - video written by ``_open_writer``.
    Outputs: none (file replaced on success).
    """
    path = Path(path)
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None or path.suffix.lower() != ".mp4" or not path.is_file():
        return
    temporary = path.with_name(path.stem + ".h264.tmp.mp4")
    command = [ffmpeg, "-y", "-loglevel", "error", "-i", str(path),
               "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
               str(temporary)]
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 0 or not temporary.is_file() or temporary.stat().st_size == 0:
        temporary.unlink(missing_ok=True)
        message = result.stderr.strip() or "ffmpeg produced no file"
        print(f"Could not convert {path.name} to H.264 ({message}).", flush=True)
        return
    temporary.replace(path)


def _write_rgb(writer, image: np.ndarray) -> None:
    """
    Append one RGB frame.

    Inputs:  writer - cv2.VideoWriter; image - (H, W, 3) uint8 RGB.
    Outputs: none.
    """
    writer.write(cv2.cvtColor(image, cv2.COLOR_RGB2BGR))


def _open_view(bowl, mesh_resolution, texture: np.ndarray, cameras: list, view: str, window_size):
    """
    Off-screen bowl viewer positioned on the first texture.

    Inputs:  bowl, mesh_resolution - geometry passed to BowlViewer.
             texture               - (H, W, 3) uint8 bowl texture.
             cameras               - rig, drawn as arrows.
             view                  - preset name.
             window_size           - (width, height) of the render.
    Outputs: (viewer, holder, image)
             holder - dict whose "texture" entry the viewer reads.
             image  - first rendered RGB frame.
    """
    from surround_bowl.viewer import VIEW_PRESETS, BowlViewer

    if view not in VIEW_PRESETS:
        raise ValueError(f"unknown view {view!r}; choose from {', '.join(VIEW_PRESETS)}")
    holder = {"texture": texture, "status": ""}

    def provider(frame, photometric, blend_debug):
        return holder["texture"], holder["status"]

    viewer = BowlViewer(bowl, mesh_resolution, provider, num_frames=1, cameras=cameras,
                        off_screen=True, window_size=window_size)
    try:
        image = viewer.grab(view)
    except Exception:
        viewer.close()
        raise
    return viewer, holder, image


def _load_or_approximate(sequences, calibration, hfov_deg, pitch_deg, height_m, span_m):
    """
    Cameras for the open videos, either loaded or assumed.

    Inputs:  sequences   - open FrameSequencers (they carry the frame size).
             calibration - optional path to calibration.json.
             hfov_deg, pitch_deg, height_m, span_m - approximate-rig parameters.
    Outputs: list of cameras in CAMERA_ORDER.
    """
    if calibration is None:
        sizes = {sequence.name: (sequence.width, sequence.height) for sequence in sequences}
        return approximate_pinhole_rig(sizes, hfov_deg, pitch_deg, height_m, span_m)
    cameras, _metadata = load_calibration(Path(calibration))
    by_name = {camera.name: camera for camera in cameras}
    missing = [name for name in CAMERA_ORDER if name not in by_name]
    if missing:
        raise ValueError(
            f"calibration {calibration} has no camera named {', '.join(missing)}. "
            f"The four names are front, rear, left and right.")
    return [adapt_camera(by_name[sequence.name], sequence.width, sequence.height)
            for sequence in sequences]


def export_surround_video(video_paths: dict, output, hfov_deg=80.0, pitch_deg=15.0,
                          height_m: float = 1.4, span_m: float = 0.4, calibration=None,
                          config: AppConfig = None, output_fps: float = None,
                          max_frames: int = None, bev_size: int = 720, render_3d: bool = True,
                          view: str = "chase", window_size=(960, 540)) -> dict:
    """
    Stitch four videos, frame by frame, into a surround video.

    Inputs:  video_paths - dict with keys front, rear, left, right.
             output      - destination video path. This is the 3D view when
                           rendering succeeds, and the top-down view otherwise.
             hfov_deg, pitch_deg, height_m, span_m - approximate rig. Ignored
                           when ``calibration`` is set.
             calibration - optional calibration.json (any supported model).
             config      - bowl / blend / texture settings. The amateur video
                           defaults are used when this is omitted.
             output_fps  - output frame rate. Defaults to the slowest input.
             max_frames  - stop after this many output frames.
             bev_size    - width and height of the top-down image.
             render_3d   - also render a bowl view with the 3D viewer.
             view        - which preset that 3D view uses.
             window_size - pixel size of the 3D render.
    Outputs: dict describing what was written (paths, frame count, coverage).
    """
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if config is None:
        config = load_config(_DEFAULT_CONFIG if _DEFAULT_CONFIG.exists() else None)
    if bev_size < 16:
        raise ValueError("bev size must be at least 16")

    sequences = open_sequences(video_paths)
    writers = []
    viewer = None
    try:
        if output_fps is None:
            output_fps = min(sequence.fps for sequence in sequences)
        output_fps = float(output_fps)
        if output_fps <= 0:
            raise ValueError("fps must be positive")

        print("Inputs (synchronised from the first frame of each file):", flush=True)
        for sequence in sequences:
            count = sequence.frame_count if sequence.frame_count > 0 else "?"
            print(f"  {sequence.name}: {sequence.width}x{sequence.height}, "
                  f"{sequence.fps:.2f} fps, {count} frames, {sequence.path}", flush=True)

        cameras = _load_or_approximate(sequences, calibration, hfov_deg, pitch_deg, height_m, span_m)
        kind = "loaded_calibration" if calibration else "approximate_pinhole"
        metadata = {
            "kind": kind,
            "videos": {name: Path(video_paths[name]).name for name in CAMERA_ORDER},
            "bowl": config.to_dict()["bowl"],
        }
        if calibration is None:
            metadata.update({
                "hfov_deg": _per_camera(hfov_deg, "hfov"),
                "pitch_deg": _per_camera(pitch_deg, "pitch"),
                "height_m": float(height_m),
                "span_m": float(span_m),
                "note": "Positions, angles and field of view are assumptions, not a measurement.",
            })
            print("Approximate rig (edit --hfov, --pitch, --height, --span, or pass "
                  "--calibration):", flush=True)
        else:
            print(f"Calibration: {calibration}", flush=True)
        for camera in cameras:
            yaw, pitch, _roll = mount_angles_from_rotation(camera.rotation)
            print(f"  {camera.name}: {camera.model}, diagonal fov {camera.fov_deg:.1f} deg, "
                  f"yaw {yaw:.1f}, pitch {pitch:.1f}, "
                  f"position {np.round(camera.position, 2).tolist()}", flush=True)
        if calibration is None and max(_per_camera(hfov_deg, "hfov").values()) <= 90.0:
            print("Horizontal field of view is 90 degrees or less. Cameras aimed at", flush=True)
            print("front, rear, left and right then leave gaps; those texels stay dark.", flush=True)
        if calibration is None and min(_per_camera(pitch_deg, "pitch").values()) < 5.0:
            print("Cameras look along the horizon. The top-down video shows only the", flush=True)
            print("ground, so it will be mostly empty. The 3D view shows the walls.", flush=True)

        calibration_path = output.with_name(output.stem + "_calibration.json")
        save_calibration(calibration_path, cameras, metadata)

        masks = {camera.name: np.ones((camera.height, camera.width), dtype=bool) for camera in cameras}
        started = time.perf_counter()
        stitcher = SurroundViewStitcher(cameras, masks, config)
        print(f"Look-up tables: {stitcher.setup_seconds:.2f} s, "
              f"texture {config.texture.width}x{config.texture.height}", flush=True)
        per_camera = {camera.name: float(lut.valid.mean())
                      for camera, lut in zip(stitcher.cameras, stitcher.luts)}
        coverage = float(stitcher.coverage.mean())
        seen = " ".join(f"{name}:{fraction:.1%}" for name, fraction in per_camera.items())
        print(f"Bowl coverage: {coverage:.1%} of texels ({seen})", flush=True)
        if coverage < 0.01:
            print("Less than 1% of the bowl is inside any camera. Raise --hfov, aim the", flush=True)
            print("cameras down with --pitch, or shrink the bowl with --flat-radius", flush=True)
            print("and --wall-height. A video is still written.", flush=True)

        budget = frame_budget(sequences, output_fps, max_frames)
        if budget == 0:
            raise RuntimeError(
                "The clips have no shared time range long enough for one output frame.")
        if budget is None:
            print("A video did not report its length; reading until one file ends.", flush=True)
        else:
            print(f"Writing {budget} frame(s) at {output_fps:.2f} fps.", flush=True)

        bev = BevCamera(size=int(bev_size), fov_deg=90.0,
                        height_m=float(config.bowl.flat_radius) * 1.05)
        use_3d = bool(render_3d)
        view_error = None
        holder = None
        top_writer = None
        view_writer = None
        top_size = None
        view_size = None
        top_path = output
        view_path = None
        preview_path = output.with_name(output.stem + "_preview.png")
        written = 0
        index = 0
        limit = budget

        while limit is None or index < limit:
            images = _read_synced(sequences, index / output_fps)
            if images is None:
                break
            result = stitcher.stitch(images)
            top_image = _even(render_floor_view(result.texture, stitcher.bowl, bev)[0])
            view_image = None
            if use_3d:
                try:
                    if viewer is None:
                        viewer, holder, view_image = _open_view(
                            stitcher.bowl, (config.texture.mesh_u, config.texture.mesh_v),
                            result.texture, cameras, view, window_size)
                        view_image = _even(view_image)
                    else:
                        holder["texture"] = result.texture
                        viewer.refresh_texture()
                        view_image = _even(viewer.grab(view))
                except Exception as exc:
                    use_3d = False
                    view_error = f"{type(exc).__name__}: {exc}"
                    if viewer is not None:
                        viewer.close()
                        viewer = None
                    print(f"3D rendering is unavailable ({view_error}).", flush=True)
                    print("Writing the top-down video only.", flush=True)
                    view_image = None

            if top_writer is None:
                if use_3d:
                    view_path = output
                    top_path = output.with_name(output.stem + "_top" + output.suffix)
                    view_size = (view_image.shape[1], view_image.shape[0])
                    view_writer = _open_writer(view_path, output_fps, view_size)
                    writers.append(view_writer)
                else:
                    top_path = output
                top_size = (top_image.shape[1], top_image.shape[0])
                top_writer = _open_writer(top_path, output_fps, top_size)
                writers.append(top_writer)
                main_frame = view_image if use_3d else top_image
                cv2.imwrite(str(preview_path), cv2.cvtColor(main_frame, cv2.COLOR_RGB2BGR))

            if (top_image.shape[1], top_image.shape[0]) != top_size:
                top_image = cv2.resize(top_image, top_size, interpolation=cv2.INTER_AREA)
            _write_rgb(top_writer, top_image)
            if view_writer is not None and view_image is not None:
                if (view_image.shape[1], view_image.shape[0]) != view_size:
                    view_image = cv2.resize(view_image, view_size, interpolation=cv2.INTER_AREA)
                _write_rgb(view_writer, view_image)
            written += 1
            index += 1
            if written == 1 or written % 10 == 0 or (limit is not None and written == limit):
                total = f"/{limit}" if limit is not None else ""
                print(f"  frame {written}{total}  stitch {result.seconds * 1000:.0f} ms", flush=True)

        if written == 0:
            raise RuntimeError("No frames were written. The videos may be empty or unreadable.")

        # Release writers before returning so the container is closed.
        for writer in writers:
            writer.release()
        writers.clear()
        if viewer is not None:
            viewer.close()
            viewer = None
        transcode_for_playback(output)
        if top_path != output:
            transcode_for_playback(top_path)

        elapsed = time.perf_counter() - started
        summary = {
            "frames": written,
            "fps": output_fps,
            "output": output,
            "top_down": top_path,
            "preview": preview_path,
            "calibration": calibration_path,
            "coverage": coverage,
            "per_camera_coverage": per_camera,
            "render_3d": use_3d,
            "view": view if use_3d else None,
            "view_error": view_error,
            "seconds": elapsed,
        }
        print(f"Wrote {written} frame(s) in {elapsed:.1f} s.", flush=True)
        print(f"  video: {output}", flush=True)
        if top_path != output:
            print(f"  top-down: {top_path}", flush=True)
        print(f"  preview: {preview_path}", flush=True)
        print(f"  calibration: {calibration_path}", flush=True)
        return summary
    finally:
        for sequence in sequences:
            sequence.close()
        for writer in writers:
            writer.release()
        if viewer is not None:
            viewer.close()


def _cli_per_camera(values, label: str):
    """
    Turn one or four command-line numbers into a rig parameter.

    Inputs:  values - list of floats from argparse; label - flag name.
    Outputs: float, or dict camera name -> float.
    """
    if len(values) == 1:
        return values[0]
    if len(values) == 4:
        return dict(zip(CAMERA_ORDER, values))
    raise SystemExit(f"{label} expects one number or four (front rear left right).")


def resolve_video_paths(front, rear, left, right, input_dir) -> dict:
    """
    Collect the four video paths from explicit arguments and a directory.

    An explicit path wins over a file found in ``input_dir``. The rear camera
    also accepts a file named ``back``.

    Inputs:  front, rear, left, right - optional paths.
             input_dir                 - optional directory of named videos.
    Outputs: dict camera name -> Path.
    """
    found = {}
    if input_dir is not None:
        for name in CAMERA_ORDER:
            path = find_video(input_dir, name)
            if path is not None:
                found[name] = path
    explicit = {"front": front, "rear": rear, "left": left, "right": right}
    for name, path in explicit.items():
        if path is not None:
            found[name] = Path(path)
    missing = [name for name in CAMERA_ORDER if name not in found]
    if missing:
        raise SystemExit(
            "Missing video(s) for: " + ", ".join(missing) + ". "
            "Pass --front, --rear, --left and --right, or --input-dir containing "
            "those file names (rear may be named back).")
    return found


def parse_args(argv=None):
    """
    Parse the video exporter's command line.

    Inputs:  argv - optional argument list (None reads sys.argv).
    Outputs: argparse.Namespace.
    """
    parser = argparse.ArgumentParser(
        description="Stitch four ordinary (non-fisheye) videos into a surround video.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--front", type=Path, help="forward-looking video")
    parser.add_argument("--rear", type=Path, help="backward-looking video (alias: back)")
    parser.add_argument("--left", type=Path, help="left-looking video")
    parser.add_argument("--right", type=Path, help="right-looking video")
    parser.add_argument("--input-dir", type=Path,
                        help="directory with front/rear/left/right video files")
    parser.add_argument("--output", type=Path, required=True, help="destination .mp4 (or .avi)")
    parser.add_argument("--calibration", type=Path,
                        help="measured calibration.json; replaces the approximate rig")
    parser.add_argument("--config", type=Path,
                        default=_DEFAULT_CONFIG if _DEFAULT_CONFIG.exists() else None,
                        help="bowl, blend and texture JSON")
    parser.add_argument("--hfov", type=float, nargs="+", default=[80.0],
                        help="horizontal field of view in degrees; one value, or four")
    parser.add_argument("--pitch", type=float, nargs="+", default=[15.0],
                        help="downward tilt in degrees; one value, or four")
    parser.add_argument("--height", type=float, default=1.4,
                        help="camera height above the ground, metres")
    parser.add_argument("--span", type=float, default=0.4,
                        help="distance from the rig centre to each camera, metres")
    parser.add_argument("--fps", type=float, help="output frame rate; default is the slowest input")
    parser.add_argument("--max-frames", type=int, help="stop after this many output frames")
    parser.add_argument("--bev-size", type=int, default=720, help="top-down image width and height")
    parser.add_argument("--view", choices=VIEW_NAMES, default="chase",
                        help="3D viewpoint written to --output")
    parser.add_argument("--no-3d", action="store_true",
                        help="write only the top-down video (much faster)")
    parser.add_argument("--window", type=int, nargs=2, default=(960, 540),
                        metavar=("WIDTH", "HEIGHT"), help="3D render size")

    bowl = parser.add_argument_group("bowl shape (overrides the config file)")
    bowl.add_argument("--flat-radius", type=float)
    bowl.add_argument("--wall-extent", type=float)
    bowl.add_argument("--wall-height", type=float)
    bowl.add_argument("--curvature", type=float)
    bowl.add_argument("--texture-width", type=int)
    bowl.add_argument("--texture-height", type=int)
    blend = parser.add_argument_group("blending")
    blend.add_argument("--no-photometric", action="store_true", help="disable exposure compensation")
    return parser.parse_args(argv)


def main(argv=None):
    """
    Command-line entry point.

    Inputs:  argv - optional argument list.
    Outputs: the summary dict from export_surround_video.
    """
    args = parse_args(argv)
    paths = resolve_video_paths(args.front, args.rear, args.left, args.right, args.input_dir)
    config = load_config(args.config)
    overrides = {
        "bowl": {"flat_radius": args.flat_radius, "wall_extent": args.wall_extent,
                 "wall_height": args.wall_height, "curvature": args.curvature},
        "texture": {"width": args.texture_width, "height": args.texture_height},
        "blend": {"photometric": False if args.no_photometric else None},
    }
    # Re-apply through load_config's caster by writing into the dataclasses.
    from surround_bowl.config import _update_dataclass
    _update_dataclass(config.bowl, {k: v for k, v in overrides["bowl"].items() if v is not None})
    _update_dataclass(config.texture, {k: v for k, v in overrides["texture"].items() if v is not None})
    if args.no_photometric:
        config.blend.photometric = False
    print(f"Bowl: {config.bowl}", flush=True)
    return export_surround_video(
        paths, args.output,
        hfov_deg=_cli_per_camera(args.hfov, "--hfov"),
        pitch_deg=_cli_per_camera(args.pitch, "--pitch"),
        height_m=args.height, span_m=args.span,
        calibration=args.calibration, config=config,
        output_fps=args.fps, max_frames=args.max_frames,
        bev_size=args.bev_size, render_3d=not args.no_3d,
        view=args.view, window_size=tuple(args.window),
    )


if __name__ == "__main__":
    main()
