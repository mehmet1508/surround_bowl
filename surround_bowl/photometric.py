"""
photometric.py
==============

Exposure / white-balance compensation between the four cameras.

Each camera runs its own auto-exposure and white balance, so the same patch of
ground looks brighter or tinted differently in neighbouring views. Blending
alone smears such differences into visible bands. We estimate one RGB gain
per camera following the gain-compensation formulation of Brown & Lowe
("Automatic Panoramic Image Stitching", IJCV 2007):

    E(g) = sum_{i<j} a_ij (g_i mu_ij - g_j mu_ji)^2  +  lambda m^2 sum_i (g_i - 1)^2

mu_ij is the mean colour of camera i inside its overlap with camera j, a_ij
the overlap's share of all overlap samples and m the mean overlap intensity
(making lambda scale free). The prior keeps the solution away from the
trivial g = 0 and anchors the overall brightness near the original images.
E is quadratic, so each channel is solved with one small linear system.

Only overlap texels on the flat floor are used: on the floor the bowl matches
the true scene geometry, so both cameras observe the same surface point. On
the walls parallax makes the cameras see different objects.
"""

import numpy as np


class GainCompensator:
    """
    Estimates per-camera RGB gains from overlapping bowl texels.

    The overlap sample indices depend only on geometry, so they are fixed at
    construction time; ``estimate`` is cheap and can run every frame.
    """

    def __init__(self, seen: np.ndarray, ground_rows: np.ndarray, prior: float,
                 max_samples_per_pair: int = 100_000, min_samples: int = 500, seed: int = 0):
        """
        Pre-compute overlap regions between every pair of cameras.

        Inputs:  seen        - (N, H, W) bool, texel is well inside camera i's
                               usable image region.
                 ground_rows - (H,) bool, texture rows lying on the flat floor.
                 prior       - lambda, strength of the g -> 1 prior.
                 max_samples_per_pair - random subsample size per overlap.
                 min_samples - overlaps smaller than this are ignored.
                 seed        - RNG seed for reproducible subsampling.
        Outputs: none.
        """
        self.num_cameras = seen.shape[0]
        self.prior = prior
        rng = np.random.default_rng(seed)
        on_ground = np.broadcast_to(ground_rows[:, None], seen.shape[1:])

        # List of (i, j, flat texel indices) for overlapping camera pairs.
        self.pairs = []
        for i in range(self.num_cameras):
            for j in range(i + 1, self.num_cameras):
                idx = np.flatnonzero(seen[i] & seen[j] & on_ground)
                if idx.size < min_samples:
                    continue
                if idx.size > max_samples_per_pair:
                    idx = rng.choice(idx, max_samples_per_pair, replace=False)
                self.pairs.append((i, j, idx))

    @staticmethod
    def _consistent_samples(ci: np.ndarray, cj: np.ndarray, k: float = 3.0) -> np.ndarray:
        """
        Reject overlap samples where the two cameras see different things.

        Objects standing on the floor (cars, poles) project to different floor
        texels in each camera (parallax), so their brightness ratio is far
        from the global exposure ratio. Samples whose log luminance ratio is
        more than k robust standard deviations (1.4826 * MAD) from the median
        are discarded.

        Inputs:  ci, cj - (M, 3) float colours of the same texels in cameras
                          i and j.
                 k      - rejection threshold in robust standard deviations.
        Outputs: (M,) bool mask of consistent samples.
        """
        ratio = np.log(ci.mean(axis=1) + 1.0) - np.log(cj.mean(axis=1) + 1.0)
        median = np.median(ratio)
        spread = 1.4826 * np.median(np.abs(ratio - median)) + 1e-6
        return np.abs(ratio - median) < k * spread

    def estimate(self, warped: list) -> np.ndarray:
        """
        Solve for the gains of the current frame.

        Inputs:  warped - list of N (H, W, 3) uint8 camera images resampled
                          onto the bowl texture.
        Outputs: (N, 3) float64 gains (multiply camera i's colours by gains[i]).
        """
        n = self.num_cameras
        gains = np.ones((n, 3))
        if not self.pairs:
            return gains

        # Flat views (no copy); only the sampled texels are converted to float.
        flat = [img.reshape(-1, 3) for img in warped]
        stats = []  # (i, j, count, mu_ij (3,), mu_ji (3,))
        for i, j, idx in self.pairs:
            ci, cj = flat[i][idx].astype(np.float64), flat[j][idx].astype(np.float64)
            # Drop clipped samples: saturated/black pixels carry no gain info.
            keep = np.all((ci > 4) & (ci < 251) & (cj > 4) & (cj < 251), axis=1)
            keep &= self._consistent_samples(ci, cj)
            if keep.sum() == 0:
                continue
            stats.append((i, j, keep.sum(), ci[keep].mean(axis=0), cj[keep].mean(axis=0)))
        if not stats:
            return gains

        total = sum(s[2] for s in stats)
        for c in range(3):
            mean_level = np.mean([0.5 * (s[3][c] + s[4][c]) for s in stats])
            reg = self.prior * mean_level ** 2
            a_mat = np.eye(n) * reg
            b_vec = np.full(n, reg)
            for i, j, count, mu_ij, mu_ji in stats:
                a = count / total
                # Normal equations of a * (g_i mu_ij - g_j mu_ji)^2.
                a_mat[i, i] += a * mu_ij[c] ** 2
                a_mat[j, j] += a * mu_ji[c] ** 2
                a_mat[i, j] -= a * mu_ij[c] * mu_ji[c]
                a_mat[j, i] -= a * mu_ij[c] * mu_ji[c]
            gains[:, c] = np.linalg.solve(a_mat, b_vec)
        return gains


def overlap_error(warped: list, pairs: list, gains: np.ndarray = None) -> float:
    """
    Mean absolute colour difference between cameras inside their overlaps.

    Inputs:  warped - list of N (H, W, 3) uint8 images in texture space.
             pairs  - GainCompensator.pairs.
             gains  - optional (N, 3) gains applied before comparing.
    Outputs: mean absolute difference in 8-bit intensity units.
    """
    gains = np.ones((len(warped), 3)) if gains is None else gains
    flat = [img.reshape(-1, 3) for img in warped]
    errors, counts = [], []
    for i, j, idx in pairs:
        diff = np.abs(flat[i][idx].astype(np.float64) * gains[i] - flat[j][idx].astype(np.float64) * gains[j])
        errors.append(diff.mean() * idx.size)
        counts.append(idx.size)
    return float(np.sum(errors) / max(np.sum(counts), 1))
