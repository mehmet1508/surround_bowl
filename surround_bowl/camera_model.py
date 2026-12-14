"""
camera_model.py
===============

Camera models used for dataset synthesis and bowl texture mapping.

Every model is a *radially symmetric* camera: a ray with incidence angle
theta (angle to the optical axis) lands at image radius r(theta) pixels from
the principal point, along the ray's azimuth:

    theta = atan2(sqrt(x^2 + y^2), z)            (x, y, z) in the camera frame
    u     = cx + r(theta) * x / sqrt(x^2 + y^2)
    v     = cy + aspect * r(theta) * y / sqrt(x^2 + y^2)

theta is computed with atan2 (not via x/z as in ``cv2.fisheye``), so points
beyond 90 deg — needed for > 180 deg lenses — project correctly.

The shared projection / unprojection logic lives in ``FisheyeCamera``;
subclasses only define the radial mapping r(theta) and its inverse:

    KannalaBrandtCamera  r = fx * theta (1 + k1 t^2 + k2 t^4 + k3 t^6 + k4 t^8)
                         (OpenCV fisheye model; used by the synthetic rig)
    RadialPolyCamera     r = k1 t + k2 t^2 + k3 t^3 + k4 t^4
                         (WoodScape / SynWoodScape "radial_poly" model)

Extrinsics are a camera-to-world rotation and the camera centre in the vehicle
frame (see geometry.py): p_world = R @ p_cam + position.
"""

import numpy as np

from surround_bowl.geometry import camera_rotation_from_mount, normalize_rows


def invert_monotonic(func, derivative, target: np.ndarray, initial: np.ndarray,
                     iterations: int = 12) -> np.ndarray:
    """
    Solve func(theta) = target for theta with Newton's method.

    Inputs:  func, derivative - vectorised callables of theta.
             target           - desired function values (any shape).
             initial          - starting guess (same shape).
             iterations       - Newton steps (realistic lenses converge in < 6).
    Outputs: theta (same shape), clipped to [0, pi].
    """
    theta = np.array(initial, dtype=np.float64, copy=True)
    for _ in range(iterations):
        slope = derivative(theta)
        theta -= (func(theta) - target) / np.where(np.abs(slope) < 1e-9, 1e-9, slope)
        np.clip(theta, 0.0, np.pi, out=theta)
    return theta


class FisheyeCamera:
    """
    Base class: a calibrated radially symmetric fisheye camera.

    Public attributes:
        name      - camera identifier (e.g. "front").
        width, height - image size in pixels.
        cx, cy    - principal point in pixels.
        aspect    - vertical / horizontal pixel scale (fy / fx).
        fov_deg   - full usable field of view in degrees (validity cut-off).
        theta_max - half of fov_deg, in radians.
        rotation  - (3, 3) camera-to-world rotation.
        position  - (3,) camera centre in the vehicle frame (metres).

    Subclasses implement ``radius_from_theta``, ``theta_from_radius`` and
    ``_intrinsics_dict``.
    """

    model = "abstract"

    def __init__(self, name: str, width: int, height: int, cx: float, cy: float, aspect: float,
                 fov_deg: float, rotation, position):
        """
        Inputs:  see class attributes.
        Outputs: none.
        """
        self.name = name
        self.width = int(width)
        self.height = int(height)
        self.cx = float(cx)
        self.cy = float(cy)
        self.aspect = float(aspect)
        self.fov_deg = float(fov_deg)
        self.theta_max = np.deg2rad(self.fov_deg) / 2.0
        self.rotation = np.asarray(rotation, dtype=np.float64).reshape(3, 3)
        self.position = np.asarray(position, dtype=np.float64).reshape(3)

    # ------------------------------------------------------------------ #
    # Radial mapping (model specific)
    # ------------------------------------------------------------------ #
    def radius_from_theta(self, theta: np.ndarray) -> np.ndarray:
        """
        Image radius (pixels, horizontal scale) of rays with incidence theta.

        Inputs:  theta - incidence angles in radians (any shape).
        Outputs: radii in pixels (same shape).
        """
        raise NotImplementedError

    def theta_from_radius(self, radius: np.ndarray) -> np.ndarray:
        """
        Inverse of ``radius_from_theta``.

        Inputs:  radius - image radii in pixels (any shape).
        Outputs: incidence angles in radians (same shape).
        """
        raise NotImplementedError

    def _intrinsics_dict(self) -> dict:
        """
        Model-specific intrinsics for serialisation.

        Inputs:  none.
        Outputs: dict including the key "model".
        """
        raise NotImplementedError

    # ------------------------------------------------------------------ #
    # Frame transforms
    # ------------------------------------------------------------------ #
    def world_to_camera(self, points_world: np.ndarray) -> np.ndarray:
        """
        Transform world points into the camera frame.

        Inputs:  points_world - (N, 3) points in the vehicle frame.
        Outputs: (N, 3) points in the OpenCV camera frame.
        """
        # (p - c) @ R is the row-vector form of R^T (p - c).
        return (points_world - self.position) @ self.rotation

    # ------------------------------------------------------------------ #
    # Projection / unprojection (shared by all models)
    # ------------------------------------------------------------------ #
    def project(self, points_world: np.ndarray):
        """
        Project world points into the image.

        Inputs:  points_world - (N, 3) points in the vehicle frame.
        Outputs: (uv, theta, valid)
                 uv    - (N, 2) pixel coordinates (float64).
                 theta - (N,) incidence angle of each point in radians.
                 valid - (N,) bool, True if inside the FOV and the image.
        """
        pc = self.world_to_camera(points_world)
        x, y, z = pc[:, 0], pc[:, 1], pc[:, 2]
        r_xy = np.hypot(x, y)
        theta = np.arctan2(r_xy, z)
        radius = self.radius_from_theta(theta)

        # Points on the optical axis map to the principal point.
        scale = np.where(r_xy > 1e-12, radius / np.maximum(r_xy, 1e-12), 0.0)
        u = self.cx + x * scale
        v = self.cy + self.aspect * y * scale
        uv = np.stack([u, v], axis=1)

        valid = (
            (theta <= self.theta_max)
            & (u >= 0.0) & (u <= self.width - 1.0)
            & (v >= 0.0) & (v <= self.height - 1.0)
        )
        return uv, theta, valid

    def _pixel_offsets(self, uv: np.ndarray):
        """
        Pixel offsets from the principal point with the aspect ratio removed.

        Inputs:  uv - (N, 2) pixel coordinates.
        Outputs: (du, dv, radius) arrays of shape (N,).
        """
        du = uv[:, 0] - self.cx
        dv = (uv[:, 1] - self.cy) / self.aspect
        return du, dv, np.hypot(du, dv)

    def pixel_theta(self, uv: np.ndarray) -> np.ndarray:
        """
        Incidence angle of the ray through each pixel.

        Inputs:  uv - (N, 2) pixel coordinates.
        Outputs: (N,) incidence angles in radians.
        """
        return self.theta_from_radius(self._pixel_offsets(uv)[2])

    def unproject(self, uv: np.ndarray) -> np.ndarray:
        """
        Back-project pixels into unit rays expressed in the world frame.

        Inputs:  uv - (N, 2) pixel coordinates.
        Outputs: (N, 3) unit ray directions in the vehicle frame (rays start at
                 ``self.position``).
        """
        du, dv, radius = self._pixel_offsets(uv)
        theta = self.theta_from_radius(radius)
        sin_t = np.sin(theta)
        scale = np.where(radius > 1e-12, sin_t / np.maximum(radius, 1e-12), 0.0)
        rays_cam = np.stack([du * scale, dv * scale, np.cos(theta)], axis=1)
        return normalize_rows(rays_cam @ self.rotation.T)

    # ------------------------------------------------------------------ #
    # Serialisation
    # ------------------------------------------------------------------ #
    def to_dict(self) -> dict:
        """
        Serialise the camera to a JSON-friendly dictionary.

        Inputs:  none.
        Outputs: dict with "intrinsics" and "extrinsics" sections.
        """
        intrinsics = {"cx": self.cx, "cy": self.cy, "fov_deg": self.fov_deg}
        intrinsics.update(self._intrinsics_dict())
        return {
            "name": self.name,
            "image_size": [self.width, self.height],
            "intrinsics": intrinsics,
            "extrinsics": {
                "rotation_cam_to_world": self.rotation.tolist(),
                "position": self.position.tolist(),
            },
        }


class KannalaBrandtCamera(FisheyeCamera):
    """
    Kannala-Brandt / OpenCV ``cv2.fisheye`` equidistant model.

    Extra attributes: fx, fy (focal lengths, px), k ((4,) coefficients).
    """

    model = "kannala_brandt"

    def __init__(self, name: str, width: int, height: int, fx: float, fy: float, cx: float, cy: float,
                 k, fov_deg: float, rotation, position):
        """
        Inputs:  see class docstrings of this class and FisheyeCamera.
        Outputs: none.
        """
        super().__init__(name, width, height, cx, cy, fy / fx, fov_deg, rotation, position)
        self.fx = float(fx)
        self.fy = float(fy)
        self.k = np.asarray(k, dtype=np.float64).reshape(4)

    def distort_theta(self, theta: np.ndarray) -> np.ndarray:
        """
        Apply the Kannala-Brandt polynomial.

        Inputs:  theta - incidence angles in radians (any shape).
        Outputs: distorted angles theta_d (same shape), in normalised units.
        """
        t2 = theta * theta
        k1, k2, k3, k4 = self.k
        # Horner evaluation of 1 + k1 t^2 + k2 t^4 + k3 t^6 + k4 t^8.
        return theta * (1.0 + t2 * (k1 + t2 * (k2 + t2 * (k3 + t2 * k4))))

    def _distort_slope(self, theta: np.ndarray) -> np.ndarray:
        """
        Derivative of ``distort_theta``.

        Inputs:  theta - angles (any shape).
        Outputs: d theta_d / d theta (same shape).
        """
        t2 = theta * theta
        k1, k2, k3, k4 = self.k
        return 1.0 + t2 * (3 * k1 + t2 * (5 * k2 + t2 * (7 * k3 + t2 * 9 * k4)))

    def radius_from_theta(self, theta: np.ndarray) -> np.ndarray:
        """See FisheyeCamera.radius_from_theta."""
        return self.fx * self.distort_theta(theta)

    def theta_from_radius(self, radius: np.ndarray) -> np.ndarray:
        """See FisheyeCamera.theta_from_radius."""
        theta_d = np.asarray(radius) / self.fx
        # invert_monotonic(f, f', target, guess) -> Newton solution of f = target.
        return invert_monotonic(self.distort_theta, self._distort_slope, theta_d, theta_d)

    def _intrinsics_dict(self) -> dict:
        """See FisheyeCamera._intrinsics_dict."""
        return {"model": self.model, "fx": self.fx, "fy": self.fy, "k": self.k.tolist()}


class RadialPolyCamera(FisheyeCamera):
    """
    WoodScape "radial_poly" model: r(theta) = k1 t + k2 t^2 + k3 t^3 + k4 t^4
    in pixels, vertical axis scaled by ``aspect``.

    Extra attributes: coeffs ((4,) polynomial coefficients k1..k4).
    """

    model = "radial_poly"

    def __init__(self, name: str, width: int, height: int, coeffs, cx: float, cy: float, aspect: float,
                 fov_deg: float, rotation, position):
        """
        Inputs:  see class docstrings of this class and FisheyeCamera.
        Outputs: none.
        """
        super().__init__(name, width, height, cx, cy, aspect, fov_deg, rotation, position)
        self.coeffs = np.asarray(coeffs, dtype=np.float64).reshape(4)

    def radius_from_theta(self, theta: np.ndarray) -> np.ndarray:
        """See FisheyeCamera.radius_from_theta."""
        k1, k2, k3, k4 = self.coeffs
        return theta * (k1 + theta * (k2 + theta * (k3 + theta * k4)))

    def _radius_slope(self, theta: np.ndarray) -> np.ndarray:
        """
        Derivative of ``radius_from_theta``.

        Inputs:  theta - angles (any shape).
        Outputs: dr / dtheta (same shape).
        """
        k1, k2, k3, k4 = self.coeffs
        return k1 + theta * (2 * k2 + theta * (3 * k3 + theta * 4 * k4))

    def theta_from_radius(self, radius: np.ndarray) -> np.ndarray:
        """See FisheyeCamera.theta_from_radius."""
        radius = np.asarray(radius, dtype=np.float64)
        # invert_monotonic(f, f', target, guess) -> Newton solution of f = target.
        return invert_monotonic(self.radius_from_theta, self._radius_slope, radius, radius / self.coeffs[0])

    def _intrinsics_dict(self) -> dict:
        """See FisheyeCamera._intrinsics_dict."""
        return {"model": self.model, "coeffs": self.coeffs.tolist(), "aspect": self.aspect}


class PinholeCamera(FisheyeCamera):
    """
    Rectilinear camera for an ordinary (non-fisheye) lens.

    The radial mapping is ``r = fx * tan(theta)``, which is the pinhole
    projection ``u = cx + fx * x / z``. It shares projection, unprojection and
    the bowl look-up tables with the fisheye models, and it is valid only in
    front of the camera (theta below 90 deg). ``fov_deg`` is the full diagonal
    field of view used as the same validity cut-off as on a fisheye.

    Extra attributes: fx, fy (focal lengths in pixels).
    """

    model = "pinhole"

    def __init__(self, name: str, width: int, height: int, fx: float, fy: float, cx: float, cy: float,
                 fov_deg: float, rotation, position):
        """
        Inputs:  see FisheyeCamera. fx, fy are focal lengths in pixels.
        Outputs: none.
        """
        super().__init__(name, width, height, cx, cy, fy / fx, fov_deg, rotation, position)
        self.fx = float(fx)
        self.fy = float(fy)

    def radius_from_theta(self, theta: np.ndarray) -> np.ndarray:
        """See FisheyeCamera.radius_from_theta. Behind-camera angles stay finite."""
        theta = np.asarray(theta, dtype=np.float64)
        # tan() diverges at 90 deg. Callers reject those rays via theta_max.
        safe = np.clip(theta, 0.0, np.pi / 2.0 - 1e-6)
        return self.fx * np.tan(safe)

    def theta_from_radius(self, radius: np.ndarray) -> np.ndarray:
        """See FisheyeCamera.theta_from_radius."""
        return np.arctan(np.asarray(radius, dtype=np.float64) / self.fx)

    def _intrinsics_dict(self) -> dict:
        """See FisheyeCamera._intrinsics_dict."""
        return {"model": self.model, "fx": self.fx, "fy": self.fy}

    @classmethod
    def from_horizontal_fov(cls, name: str, width: int, height: int, hfov_deg: float,
                            yaw_deg: float, pitch_deg: float, position, roll_deg: float = 0.0,
                            cx: float = None, cy: float = None):
        """
        Build a pinhole camera from a horizontal field of view and mount angles.

        Square pixels are assumed. ``fov_deg`` is set from the image corners so
        every pixel of the frame is inside the validity cut-off.

        Inputs:  name, width, height - identity and image size in pixels.
                 hfov_deg             - full horizontal field of view, degrees.
                 yaw_deg, pitch_deg, roll_deg - mount angles (see geometry.py).
                 position             - (3,) camera centre in the vehicle frame.
                 cx, cy               - principal point; image centre when omitted.
        Outputs: PinholeCamera.
        """
        hfov_deg = float(hfov_deg)
        if not 1.0 < hfov_deg < 175.0:
            raise ValueError(
                f"horizontal field of view must be between 1 and 175 degrees, got {hfov_deg}. "
                "Lenses wider than about 120 degrees are usually fisheye and need the "
                "kannala_brandt or radial_poly model.")
        if cx is None:
            cx = (width - 1) / 2.0
        if cy is None:
            cy = (height - 1) / 2.0
        fx = ((width - 1) / 2.0) / np.tan(np.deg2rad(hfov_deg) / 2.0)
        fy = fx
        aspect = fy / fx
        corner_radius = 0.0
        for u in (0.0, float(width - 1)):
            for v in (0.0, float(height - 1)):
                corner_radius = max(corner_radius, float(np.hypot(u - cx, (v - cy) / aspect)))
        # A hair above the corner ray so the corner pixels survive the <= cut-off.
        fov_deg = min(179.0, np.rad2deg(np.arctan(corner_radius / fx)) * 2.0 + 0.05)
        rotation = camera_rotation_from_mount(yaw_deg, pitch_deg, roll_deg)
        return cls(name, width, height, fx, fy, cx, cy, fov_deg, rotation, position)


def camera_from_dict(data: dict) -> FisheyeCamera:
    """
    Build a camera of the right model from ``FisheyeCamera.to_dict`` output.

    Inputs:  data - camera dictionary (as stored in calibration.json).
    Outputs: KannalaBrandtCamera, RadialPolyCamera or PinholeCamera.
    """
    intr, extr = data["intrinsics"], data["extrinsics"]
    width, height = data["image_size"]
    common = dict(name=data["name"], width=width, height=height, cx=intr["cx"], cy=intr["cy"],
                  fov_deg=intr["fov_deg"], rotation=extr["rotation_cam_to_world"],
                  position=extr["position"])
    model = intr.get("model", "kannala_brandt")
    if model == KannalaBrandtCamera.model:
        return KannalaBrandtCamera(fx=intr["fx"], fy=intr["fy"], k=intr["k"], **common)
    if model == RadialPolyCamera.model:
        return RadialPolyCamera(coeffs=intr["coeffs"], aspect=intr["aspect"], **common)
    if model == PinholeCamera.model:
        return PinholeCamera(fx=intr["fx"], fy=intr["fy"], **common)
    raise ValueError(f"Unsupported camera model: {model}")
