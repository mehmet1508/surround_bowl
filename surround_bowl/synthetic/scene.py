"""
scene.py
========

Minimal vectorised ray tracer used to synthesise surround-view images.

The scene is built from analytic primitives (ground plane, axis-aligned boxes,
vertical cylinders and an enclosing ring of building facades). Every primitive
implements the same small interface:

    intersect(origins, dirs) -> t        nearest hit distance (inf = miss)
    normals(points)          -> (N, 3)   surface normals at hit points
    albedo(points)           -> (N, 3)   linear RGB reflectance

Shading is Lambertian with one directional sun, an ambient sky term and hard
shadows (one shadow ray per hit). Rays that hit nothing see the sky gradient.

``build_parking_lot`` assembles the fixed test scene: a parking lot with lane
markings, parked cars, bollards, a pillar, a pedestrian-sized cylinder, a low
wall and surrounding buildings, plus the ego vehicle at a given position.
"""

import numpy as np

from surround_bowl.synthetic import textures

_EPS = 1e-4


class Plane:
    """Infinite ground plane z = 0 with the parking-lot texture."""

    occluder = False

    def intersect(self, origins: np.ndarray, dirs: np.ndarray) -> np.ndarray:
        """
        Ray / plane intersection.

        Inputs:  origins, dirs - (N, 3) ray origins and unit directions.
        Outputs: (N,) hit distances (inf where the ray does not go down).
        """
        down = dirs[:, 2] < -1e-9
        t = np.full(origins.shape[0], np.inf)
        t[down] = -origins[down, 2] / dirs[down, 2]
        t[t <= _EPS] = np.inf
        return t

    def normals(self, points: np.ndarray) -> np.ndarray:
        """
        Inputs:  points - (N, 3) hit points.
        Outputs: (N, 3) normals (all +z).
        """
        return np.tile([0.0, 0.0, 1.0], (points.shape[0], 1))

    def albedo(self, points: np.ndarray) -> np.ndarray:
        """
        Inputs:  points - (N, 3) hit points.
        Outputs: (N, 3) ground albedo (textures.ground_albedo of x, y).
        """
        return textures.ground_albedo(points[:, 0], points[:, 1])


class Box:
    """Axis-aligned box with a checker-modulated solid colour."""

    occluder = True

    def __init__(self, lo, hi, color, checker: bool = True):
        """
        Inputs:  lo, hi  - (3,) opposite corners (m).
                 color   - (3,) linear RGB base colour.
                 checker - modulate with a 0.5 m checkerboard if True.
        Outputs: none.
        """
        self.lo = np.asarray(lo, dtype=np.float64)
        self.hi = np.asarray(hi, dtype=np.float64)
        self.color = np.asarray(color, dtype=np.float32)
        self.checker = checker

    def intersect(self, origins: np.ndarray, dirs: np.ndarray) -> np.ndarray:
        """
        Slab-method ray / box intersection (hits from outside only).

        Inputs:  origins, dirs - (N, 3) rays.
        Outputs: (N,) hit distances (inf = miss).
        """
        with np.errstate(divide="ignore", invalid="ignore"):
            inv = 1.0 / dirs
            t1 = (self.lo - origins) * inv
            t2 = (self.hi - origins) * inv
        t_near = np.nanmax(np.minimum(t1, t2), axis=1)
        t_far = np.nanmin(np.maximum(t1, t2), axis=1)
        hit = (t_far >= t_near) & (t_near > _EPS)
        return np.where(hit, t_near, np.inf)

    def normals(self, points: np.ndarray) -> np.ndarray:
        """
        Inputs:  points - (N, 3) points on the box surface.
        Outputs: (N, 3) outward face normals.
        """
        # The face whose plane is closest to the point is the one that was hit.
        dist = np.concatenate([np.abs(points - self.lo), np.abs(points - self.hi)], axis=1)
        face = np.argmin(dist, axis=1)
        normal = np.zeros_like(points)
        axis = face % 3
        normal[np.arange(points.shape[0]), axis] = np.where(face < 3, -1.0, 1.0)
        return normal

    def albedo(self, points: np.ndarray) -> np.ndarray:
        """
        Inputs:  points - (N, 3) hit points.
        Outputs: (N, 3) albedo (textures.checker_albedo or flat colour).
        """
        if self.checker:
            return textures.checker_albedo(points, self.color)
        return np.tile(self.color, (points.shape[0], 1))


class Cylinder:
    """Closed vertical cylinder (side + top cap) with horizontal bands."""

    occluder = True

    def __init__(self, center_xy, radius: float, height: float, color):
        """
        Inputs:  center_xy - (2,) axis position (m).
                 radius    - radius (m).
                 height    - height above ground (m).
                 color     - (3,) linear RGB base colour.
        Outputs: none.
        """
        self.center = np.asarray(center_xy, dtype=np.float64)
        self.radius = radius
        self.height = height
        self.color = np.asarray(color, dtype=np.float32)

    def intersect(self, origins: np.ndarray, dirs: np.ndarray) -> np.ndarray:
        """
        Ray / cylinder intersection (outside surface and top cap).

        Inputs:  origins, dirs - (N, 3) rays.
        Outputs: (N,) hit distances (inf = miss).
        """
        ox, oy = origins[:, 0] - self.center[0], origins[:, 1] - self.center[1]
        dx, dy = dirs[:, 0], dirs[:, 1]
        a = dx * dx + dy * dy
        b = 2.0 * (ox * dx + oy * dy)
        c = ox * ox + oy * oy - self.radius ** 2
        disc = b * b - 4 * a * c
        with np.errstate(divide="ignore", invalid="ignore"):
            t_side = (-b - np.sqrt(disc)) / (2 * a)
        z_side = origins[:, 2] + t_side * dirs[:, 2]
        side_ok = (disc >= 0) & (a > 1e-12) & (t_side > _EPS) & (z_side >= 0) & (z_side <= self.height)
        t_side = np.where(side_ok, t_side, np.inf)

        with np.errstate(divide="ignore", invalid="ignore"):
            t_cap = (self.height - origins[:, 2]) / dirs[:, 2]
        cap_x, cap_y = ox + t_cap * dx, oy + t_cap * dy
        cap_ok = (t_cap > _EPS) & (cap_x * cap_x + cap_y * cap_y <= self.radius ** 2)
        t_cap = np.where(cap_ok, t_cap, np.inf)
        return np.minimum(t_side, t_cap)

    def normals(self, points: np.ndarray) -> np.ndarray:
        """
        Inputs:  points - (N, 3) points on the cylinder.
        Outputs: (N, 3) outward normals.
        """
        radial = points[:, :2] - self.center
        normal = np.zeros_like(points)
        on_cap = np.abs(points[:, 2] - self.height) < 1e-3
        normal[:, :2] = radial / np.maximum(np.linalg.norm(radial, axis=1, keepdims=True), 1e-12)
        normal[on_cap] = [0.0, 0.0, 1.0]
        return normal

    def albedo(self, points: np.ndarray) -> np.ndarray:
        """
        Inputs:  points - (N, 3) hit points.
        Outputs: (N, 3) banded albedo (textures.banded_albedo of z).
        """
        return textures.banded_albedo(points[:, 2], self.color)


class FacadeRing:
    """Inside surface of a large cylinder: buildings surrounding the scene."""

    occluder = False

    def __init__(self, radius: float, height: float):
        """
        Inputs:  radius - ring radius (m); height - building height (m).
        Outputs: none.
        """
        self.radius = radius
        self.height = height

    def intersect(self, origins: np.ndarray, dirs: np.ndarray) -> np.ndarray:
        """
        Ray / inner-cylinder intersection (far root).

        Inputs:  origins, dirs - (N, 3) rays starting inside the ring.
        Outputs: (N,) hit distances (inf = ray passes above the buildings).
        """
        a = dirs[:, 0] ** 2 + dirs[:, 1] ** 2
        b = 2.0 * (origins[:, 0] * dirs[:, 0] + origins[:, 1] * dirs[:, 1])
        c = origins[:, 0] ** 2 + origins[:, 1] ** 2 - self.radius ** 2
        with np.errstate(divide="ignore", invalid="ignore"):
            t = (-b + np.sqrt(b * b - 4 * a * c)) / (2 * a)
        z = origins[:, 2] + t * dirs[:, 2]
        ok = (a > 1e-12) & (t > _EPS) & (z >= 0) & (z <= self.height)
        return np.where(ok, t, np.inf)

    def normals(self, points: np.ndarray) -> np.ndarray:
        """
        Inputs:  points - (N, 3) points on the facade.
        Outputs: (N, 3) inward-facing normals.
        """
        normal = np.zeros_like(points)
        normal[:, :2] = -points[:, :2] / self.radius
        return normal

    def albedo(self, points: np.ndarray) -> np.ndarray:
        """
        Inputs:  points - (N, 3) hit points.
        Outputs: (N, 3) facade albedo (textures.facade_albedo).
        """
        arc = self.radius * np.arctan2(points[:, 1], points[:, 0])
        return textures.facade_albedo(arc, points[:, 2])


class Scene:
    """
    Collection of primitives plus lighting.

    Public attributes:
        primitives - list of primitives; the index is the object id.
        ego_ids    - set of object ids belonging to the ego vehicle.
    """

    def __init__(self, primitives: list, ego_ids: set, sun_azimuth_deg=135.0, sun_elevation_deg=50.0):
        """
        Inputs:  primitives - list of primitive objects.
                 ego_ids    - indices of primitives forming the ego vehicle.
                 sun_azimuth_deg, sun_elevation_deg - sun direction.
        Outputs: none.
        """
        self.primitives = primitives
        self.ego_ids = set(ego_ids)
        az, el = np.deg2rad([sun_azimuth_deg, sun_elevation_deg])
        self.sun_dir = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
        self.sun_color = np.array([1.0, 0.96, 0.88], dtype=np.float32) * 0.85
        self.ambient = np.array([0.32, 0.36, 0.42], dtype=np.float32)

    def _nearest_hit(self, origins: np.ndarray, dirs: np.ndarray):
        """
        Closest intersection over all primitives.

        Inputs:  origins, dirs - (N, 3) rays.
        Outputs: (t, ids) - (N,) distances and (N,) object ids (-1 = sky).
        """
        all_t = np.stack([prim.intersect(origins, dirs) for prim in self.primitives])
        ids = np.argmin(all_t, axis=0)
        t = all_t[ids, np.arange(origins.shape[0])]
        ids[~np.isfinite(t)] = -1
        return t, ids

    def _in_shadow(self, points: np.ndarray) -> np.ndarray:
        """
        Shadow test towards the sun against occluding primitives.

        Inputs:  points - (N, 3) points slightly offset from their surface.
        Outputs: (N,) bool, True if the sun is blocked.
        """
        dirs = np.broadcast_to(self.sun_dir, points.shape)
        blocked = np.zeros(points.shape[0], dtype=bool)
        for prim in self.primitives:
            if prim.occluder:
                blocked |= np.isfinite(prim.intersect(points, dirs))
        return blocked

    def trace(self, origins: np.ndarray, dirs: np.ndarray):
        """
        Shade a batch of camera rays.

        Inputs:  origins, dirs - (N, 3) rays (unit directions).
        Outputs: (radiance, ids)
                 radiance - (N, 3) float32 linear RGB.
                 ids      - (N,) int object id per ray (-1 = sky).
        """
        t, ids = self._nearest_hit(origins, dirs)
        radiance = textures.sky_radiance(dirs)
        for obj_id, prim in enumerate(self.primitives):
            sel = np.flatnonzero(ids == obj_id)
            if sel.size == 0:
                continue
            points = origins[sel] + t[sel, None] * dirs[sel]
            normal = prim.normals(points)
            # Make normals face the viewer (handles back faces consistently).
            facing = np.sum(normal * dirs[sel], axis=1) > 0
            normal[facing] *= -1
            lambert = np.clip(normal @ self.sun_dir, 0.0, None)
            lit = ~self._in_shadow(points + normal * 1e-3)
            light = self.ambient[None, :] + self.sun_color[None, :] * (lambert * lit)[:, None]
            radiance[sel] = prim.albedo(points) * light
        return radiance, ids


def _car(x_center: float, y_range, color) -> list:
    """
    Two-box parked car (body + cabin), oriented across the parking bay.

    Inputs:  x_center - bay centre along x (m).
             y_range  - (y_min, y_max) extent along y (m).
             color    - (3,) linear RGB paint colour.
    Outputs: list of two Box primitives.
    """
    y0, y1 = y_range
    inset = 0.25 * (y1 - y0)
    return [
        Box([x_center - 0.9, y0, 0.25], [x_center + 0.9, y1, 0.95], color),
        Box([x_center - 0.8, y0 + inset, 0.95], [x_center + 0.8, y1 - inset, 1.45],
            np.asarray(color) * 0.6, checker=False),
    ]


def build_parking_lot(ego_box_lo, ego_box_hi) -> Scene:
    """
    Assemble the fixed synthetic test scene.

    Inputs:  ego_box_lo, ego_box_hi - (3,) corners of the ego-vehicle body in
                                      world coordinates (m).
    Outputs: Scene instance.
    """
    prims = [Plane(), FacadeRing(radius=40.0, height=15.0)]

    # Parked cars in the left (y > 0) and right (y < 0) bays.
    for x, color in [(-6.5, (0.6, 0.6, 0.62)), (-3.9, (0.55, 0.05, 0.05)),
                     (1.3, (0.05, 0.15, 0.45)), (6.5, (0.7, 0.7, 0.68))]:
        prims += _car(x, (5.8, 10.0), color)
    for x, color in [(-1.3, (0.08, 0.08, 0.09)), (3.9, (0.65, 0.45, 0.05)), (9.1, (0.1, 0.4, 0.15))]:
        prims += _car(x, (-10.0, -5.8), color)

    # Thin vertical objects close to the vehicle (stress-test for the bowl).
    orange = (0.85, 0.3, 0.03)
    for x, y in [(4.0, 5.0), (-2.0, 5.0), (4.0, -5.0), (-6.0, -5.0)]:
        prims.append(Cylinder((x, y), 0.12, 1.0, orange))
    prims.append(Cylinder((3.0, -2.6), 0.25, 1.8, (0.2, 0.35, 0.6)))   # pedestrian-sized
    prims.append(Box([-5.3, 2.7, 0.0], [-4.7, 3.3, 4.0], (0.55, 0.55, 0.5)))  # pillar
    prims.append(Box([16.0, -8.0, 0.0], [16.4, 8.0, 2.2], (0.6, 0.55, 0.45)))  # low wall ahead

    ego_id = len(prims)
    prims.append(Box(ego_box_lo, ego_box_hi, (0.05, 0.08, 0.2), checker=False))
    return Scene(prims, {ego_id})
