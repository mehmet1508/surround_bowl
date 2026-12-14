"""
viewer.py
=========

Interactive 3D viewer for the textured bowl (rendering step of the method).

The bowl mesh from bowl.py is uploaded once; only its texture changes when the
frame, the photometric setting or the debug mode changes. A virtual camera can
be moved freely with the mouse (VTK trackball: left-drag orbit, wheel / right-
drag zoom, middle-drag or shift-drag pan) or snapped to preset viewpoints.

Keyboard:
    1 top-down   2 chase   3 front   4 left   5 right   6 rear-oblique
    Right / Left  next / previous frame
    g  toggle photometric (gain) compensation
    o  toggle blend-weight (overlap) visualisation
       (red=front, blue=rear, green=left, yellow=right)
    m  toggle mesh wireframe overlay
    c  toggle camera markers and vehicle model
    h  toggle help text          q  quit

The viewer is decoupled from the stitching pipeline through a
``texture_provider`` callable, so it can display any bowl texture source.
"""

from typing import Callable

import numpy as np
import pyvista as pv

from surround_bowl.bowl import BowlSurface

# Preset virtual-camera poses: (position, focal point, view-up) in metres.
VIEW_PRESETS = {
    "top": ((0.0, 0.0, 30.0), (0.0, 0.0, 0.0), (1.0, 0.0, 0.0)),
    "chase": ((-10.0, 0.0, 6.0), (4.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
    "front": ((9.0, 0.0, 5.0), (-3.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
    "left": ((0.0, 8.0, 6.0), (0.0, -4.0, 0.0), (0.0, 0.0, 1.0)),
    "right": ((0.0, -8.0, 6.0), (0.0, 4.0, 0.0), (0.0, 0.0, 1.0)),
    "oblique": ((-7.0, 6.0, 7.0), (2.0, -1.5, 0.0), (0.0, 0.0, 1.0)),
}
_VIEW_KEYS = {"1": "top", "2": "chase", "3": "front", "4": "left", "5": "right", "6": "oblique"}
_MARKER_COLORS = ["#e63c3c", "#3c78e6", "#3cc85a", "#f0c828"]

HELP_TEXT = ("1-6 views (top/chase/front/left/right/oblique) | <-/-> frame | "
             "g gains | o blend map | m mesh | c car | h help | q quit")

# texture_provider(frame_index, photometric, blend_debug) -> (texture, status)
TextureProvider = Callable[[int, bool, bool], tuple]


def to_pyvista_texture(texture: np.ndarray) -> pv.Texture:
    """
    Wrap a bowl texture for VTK.

    Inputs:  texture - (H, W, 3) uint8, row 0 = bowl centre (v = 0).
    Outputs: pv.Texture with linear filtering and mip-mapping.
    """
    # pv.Texture(array) treats row 0 as the *top* of the image (t = 1); flip so
    # that row 0 maps to t = 0 as defined by BowlSurface.texel_grid.
    tex = pv.Texture(np.ascontiguousarray(np.flipud(texture)))
    tex.interpolate = True
    tex.mipmap = True   # reduces aliasing on the far, steep bowl walls
    return tex


def build_bowl_polydata(bowl: BowlSurface, n_u: int, n_v: int) -> pv.PolyData:
    """
    Convert the bowl mesh into a textured PyVista PolyData.

    Inputs:  bowl     - BowlSurface.
             n_u, n_v - mesh resolution (azimuth, radial).
    Outputs: pv.PolyData with active texture coordinates.
    """
    # BowlSurface.mesh(n_u, n_v) -> (vertices, triangle indices, uv coords).
    vertices, faces, uv = bowl.mesh(n_u, n_v)
    # VTK face array format: [3, i0, i1, i2, 3, ...].
    vtk_faces = np.hstack([np.full((faces.shape[0], 1), 3), faces]).ravel()
    mesh = pv.PolyData(vertices, vtk_faces)
    mesh.active_texture_coordinates = uv.astype(np.float32)
    return mesh


def build_vehicle_meshes(box_lo, box_hi) -> list:
    """
    Simple two-box vehicle placeholder occupying the unseen area.

    Inputs:  box_lo, box_hi - (3,) corners of the vehicle body (m).
    Outputs: list of pv.PolyData (body, cabin).
    """
    lo, hi = np.asarray(box_lo, float), np.asarray(box_hi, float)
    length, width = hi[0] - lo[0], hi[1] - lo[1]
    body = pv.Box(bounds=(lo[0], hi[0], lo[1], hi[1], lo[2], lo[2] + 0.6 * (hi[2] - lo[2])))
    cabin = pv.Box(bounds=(lo[0] + 0.25 * length, hi[0] - 0.3 * length,
                           lo[1] + 0.08 * width, hi[1] - 0.08 * width,
                           lo[2] + 0.6 * (hi[2] - lo[2]), hi[2]))
    return [body, cabin]


class BowlViewer:
    """
    PyVista window showing the textured bowl, vehicle model and cameras.
    """

    def __init__(self, bowl: BowlSurface, mesh_resolution: tuple, texture_provider: TextureProvider,
                 num_frames: int, cameras: list, vehicle_box=None, off_screen: bool = False,
                 window_size=(1400, 900)):
        """
        Create the scene graph.

        Inputs:  bowl             - BowlSurface providing geometry.
                 mesh_resolution  - (n_u, n_v) vertex counts of the render mesh.
                 texture_provider - callable returning (texture, status text).
                 num_frames       - number of frames available.
                 cameras          - list of FisheyeCamera (for markers).
                 vehicle_box      - optional ((3,), (3,)) body corners.
                 off_screen       - render without a window (screenshots).
                 window_size      - (width, height) in pixels.
        Outputs: none.
        """
        self.provider = texture_provider
        self.num_frames = num_frames
        self.frame = 0
        self.photometric = True
        self.blend_debug = False

        self.plotter = pv.Plotter(off_screen=off_screen, window_size=window_size)
        self.plotter.set_background("#1b1d22", top="#3a4252")
        self.plotter.enable_anti_aliasing("ssaa")

        self.bowl_mesh = build_bowl_polydata(bowl, *mesh_resolution)
        texture, status = self._fetch_texture()
        # Unlit rendering: the texture already carries the observed radiance.
        self.bowl_actor = self.plotter.add_mesh(self.bowl_mesh, texture=to_pyvista_texture(texture),
                                                lighting=False, name="bowl")
        self.wire_actor = self.plotter.add_mesh(self.bowl_mesh.extract_all_edges(), color="white",
                                                opacity=0.15, name="wire")
        self.wire_actor.SetVisibility(False)

        self.car_actors = self._add_vehicle_and_cameras(cameras, vehicle_box)
        self.help_actor = self.plotter.add_text(HELP_TEXT, position="lower_left", font_size=9,
                                                color="white", name="help")
        self.status_actor = self.plotter.add_text(status, position="upper_left", font_size=10,
                                                  color="white", name="status")
        self.plotter.camera.view_angle = 60.0
        self.set_view("chase")
        self._disable_vtk_default_keys()
        self._register_keys()

    # ------------------------------------------------------------------ #
    # Scene construction
    # ------------------------------------------------------------------ #
    def _add_vehicle_and_cameras(self, cameras: list, vehicle_box) -> list:
        """
        Add the vehicle placeholder and one arrow per camera.

        Inputs:  cameras     - list of FisheyeCamera.
                 vehicle_box - optional (lo, hi) corners; derived from the
                               camera positions when None.
        Outputs: list of the created actors (toggled together).
        """
        if vehicle_box is None:
            positions = np.array([cam.position for cam in cameras])
            vehicle_box = (positions.min(axis=0) * [1, 1, 0] + [0, 0, 0.25], positions.max(axis=0))
        actors = [self.plotter.add_mesh(part, color="#2b3550", smooth_shading=True,
                                        specular=0.4, opacity=0.95)
                  for part in build_vehicle_meshes(*vehicle_box)]
        for cam, color in zip(cameras, _MARKER_COLORS):
            # Third column of R_cam_to_world = optical axis in the world frame.
            arrow = pv.Arrow(start=cam.position, direction=cam.rotation[:, 2], scale=0.7)
            actors.append(self.plotter.add_mesh(arrow, color=color))
        return actors

    def _disable_vtk_default_keys(self) -> None:
        """
        Switch off VTK's built-in single-key actions (e.g. '3' = stereo,
        'w' = wireframe, 'f' = fly-to) so they do not fire alongside ours.

        vtkInteractorStyle only runs its default OnChar handler when no
        observer is registered for CharEvent, so a no-op observer disables it.
        PyVista key events use KeyPressEvent and are unaffected.

        Inputs:  none.
        Outputs: none.
        """
        if self.plotter.iren is None:  # off-screen plotters have no interactor
            return
        style = self.plotter.iren.interactor.GetInteractorStyle()
        if style is not None:
            style.AddObserver("CharEvent", lambda _obj, _event: None)

    def _register_keys(self) -> None:
        """
        Bind keyboard shortcuts (see module docstring).

        Inputs:  none.
        Outputs: none.
        """
        for key, view in _VIEW_KEYS.items():
            self.plotter.add_key_event(key, lambda v=view: self._on_view(v))
        self.plotter.add_key_event("Right", lambda: self.show_frame(self.frame + 1))
        self.plotter.add_key_event("Left", lambda: self.show_frame(self.frame - 1))
        self.plotter.add_key_event("g", self._toggle_photometric)
        self.plotter.add_key_event("o", self._toggle_blend_debug)
        self.plotter.add_key_event("m", lambda: self._toggle_actors([self.wire_actor]))
        self.plotter.add_key_event("c", lambda: self._toggle_actors(self.car_actors))
        self.plotter.add_key_event("h", lambda: self._toggle_actors([self.help_actor]))

    # ------------------------------------------------------------------ #
    # State changes
    # ------------------------------------------------------------------ #
    def _fetch_texture(self):
        """
        Ask the provider for the texture of the current state.

        Inputs:  none.
        Outputs: (texture, status text).
        """
        return self.provider(self.frame, self.photometric, self.blend_debug)

    def refresh_texture(self) -> None:
        """
        Re-fetch and upload the bowl texture, then redraw.

        Inputs:  none.
        Outputs: none.
        """
        texture, status = self._fetch_texture()
        self.bowl_actor.texture = to_pyvista_texture(texture)
        self.status_actor.SetText(2, status)  # 2 = upper-left corner slot
        self.plotter.render()

    def show_frame(self, index: int) -> None:
        """
        Display another frame (wraps around).

        Inputs:  index - requested frame index.
        Outputs: none.
        """
        self.frame = index % self.num_frames
        self.refresh_texture()

    def set_view(self, name: str) -> None:
        """
        Move the virtual camera to a preset viewpoint.

        Inputs:  name - key of VIEW_PRESETS.
        Outputs: none.
        """
        self.plotter.camera_position = VIEW_PRESETS[name]
        self.plotter.reset_camera_clipping_range()

    def _on_view(self, name: str) -> None:
        """
        Keyboard handler for preset views.

        Inputs:  name - preset name.
        Outputs: none.
        """
        self.set_view(name)
        self.plotter.render()

    def _toggle_photometric(self) -> None:
        """
        Keyboard handler: switch gain compensation on/off.

        Inputs:  none.
        Outputs: none.
        """
        self.photometric = not self.photometric
        self.refresh_texture()

    def _toggle_blend_debug(self) -> None:
        """
        Keyboard handler: switch between camera texture and blend-weight map.

        Inputs:  none.
        Outputs: none.
        """
        self.blend_debug = not self.blend_debug
        self.refresh_texture()

    def _toggle_actors(self, actors: list) -> None:
        """
        Flip the visibility of a group of actors.

        Inputs:  actors - list of VTK actors.
        Outputs: none.
        """
        for actor in actors:
            actor.SetVisibility(not actor.GetVisibility())
        self.plotter.render()

    # ------------------------------------------------------------------ #
    # Entry points
    # ------------------------------------------------------------------ #
    def run(self) -> None:
        """
        Open the interactive window (blocks until closed).

        Inputs:  none.
        Outputs: none.
        """
        self.plotter.show(title="Surround view - 3D bowl")

    def screenshot(self, path, view: str, show_help: bool = False) -> None:
        """
        Render one image from a preset viewpoint.

        Inputs:  path      - output PNG path.
                 view      - key of VIEW_PRESETS.
                 show_help - keep the help text in the image.
        Outputs: none (file written).
        """
        self.help_actor.SetVisibility(show_help)
        self.set_view(view)
        self.plotter.render()
        self.plotter.screenshot(str(path))

    def grab(self, view: str) -> np.ndarray:
        """
        Render one preset viewpoint into an array.

        Inputs:  view - key of VIEW_PRESETS.
        Outputs: (H, W, 3) uint8 RGB image. Help and status text are hidden.
        """
        self.help_actor.SetVisibility(False)
        self.status_actor.SetVisibility(False)
        self.set_view(view)
        self.plotter.render()
        # plotter.screenshot(return_img=True) -> (H, W, 3) or (H, W, 4) RGB.
        image = np.asarray(self.plotter.screenshot(return_img=True))
        if image.ndim == 3 and image.shape[2] > 3:
            image = image[:, :, :3]
        return np.ascontiguousarray(image)

    def close(self) -> None:
        """
        Release the render window.

        Inputs:  none.
        Outputs: none.
        """
        self.plotter.close()
