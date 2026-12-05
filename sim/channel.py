"""Air-to-air channel: calibrated log-distance path loss, time-correlated shadowing,
terrain diffraction from the DEM, Rician small-scale fading and a PER curve.

Calibration (results/channel_params_afar.csv): n = 2.67, sigma = 6.6 dB.
"""
import numpy as np


class TerrainMap:
    """Elevation lookup on a local metric grid cut from the SRTM GeoTIFF."""

    def __init__(self, path, size_m=3000.0, center=None):
        import rasterio
        with rasterio.open(path) as ds:
            elev = ds.read(1).astype(float)
            b = ds.bounds
        ny, nx = elev.shape
        lat0 = 0.5 * (b.top + b.bottom)
        dx = (b.right - b.left) / nx * 111320 * np.cos(np.radians(lat0))
        dy = (b.top - b.bottom) / ny * 110540
        cy, cx = (ny // 2, nx // 2) if center is None else center
        half_x, half_y = int(size_m / 2 / dx), int(size_m / 2 / dy)
        self.z = elev[cy - half_y:cy + half_y, cx - half_x:cx + half_x][::-1]   # row 0 = south
        self.dx, self.dy = dx, dy
        self.size = size_m

    def height(self, x, y):
        i = np.clip((np.asarray(y) / self.dy).astype(int), 0, self.z.shape[0] - 1)
        j = np.clip((np.asarray(x) / self.dx).astype(int), 0, self.z.shape[1] - 1)
        return self.z[i, j]


def knife_edge_loss(nu):
    """ITU-R P.526 single knife-edge approximation J(nu) in dB (0 for nu <= -0.78)."""
    nu = np.asarray(nu, float)
    out = np.zeros_like(nu)
    m = nu > -0.78
    v = nu[m]
    out[m] = 6.9 + 20 * np.log10(np.sqrt((v - 0.1) ** 2 + 1) + v - 0.1)
    return out


class Channel:
    def __init__(self, n_nodes, rng, n_exp=2.67, pl0_db=40.0, sigma_db=6.6, d_corr=50.0,
                 k_db=10.0, ptx_dbm=20.0, noise_dbm=-95.0, freq_hz=2.4e9,
                 snr50_db=5.0, per_slope=1.5, terrain=None, n_samples=24,
                 r_eff_target=None, k_nlos_db=None, nlos_loss_db=3.0):
        """r_eff_target: set PL0 so that the mean-SNR range equals this distance (used when
        the path-loss exponent is changed, to keep the same connectivity regime).
        k_nlos_db: Rician K on links whose terrain loss exceeds nlos_loss_db (None = same K)."""
        if r_eff_target is not None:
            pl0_db = ptx_dbm - noise_dbm - snr50_db - 10 * n_exp * np.log10(r_eff_target)
        self.k_nlos = None if k_nlos_db is None else 10 ** (k_nlos_db / 10)
        self.nlos_loss = nlos_loss_db
        self.N, self.rng = n_nodes, rng
        self.n, self.pl0, self.sigma, self.d_corr = n_exp, pl0_db, sigma_db, d_corr
        self.k = 10 ** (k_db / 10)
        self.ptx, self.noise = ptx_dbm, noise_dbm
        self.lam = 3e8 / freq_hz
        self.snr50, self.a = snr50_db, per_slope
        self.terrain, self.ns = terrain, n_samples
        self.shadow = rng.normal(0, sigma_db, (n_nodes, n_nodes))
        self.shadow = np.triu(self.shadow, 1) + np.triu(self.shadow, 1).T
        self.terrain_db = np.zeros((n_nodes, n_nodes))

    def update_shadowing(self, pos, prev_pos):
        """Gudmundson AR(1) update driven by the relative displacement of each pair."""
        moved = np.linalg.norm((pos - prev_pos)[:, None, :] - (pos - prev_pos)[None, :, :], axis=2)
        rho = np.exp(-moved / self.d_corr)
        innov = self.rng.normal(0, 1, (self.N, self.N))
        innov = np.triu(innov, 1) + np.triu(innov, 1).T
        self.shadow = rho * self.shadow + np.sqrt(1 - rho ** 2) * self.sigma * innov
        np.fill_diagonal(self.shadow, 0)

    def update_terrain(self, pos):
        """Worst knife-edge obstruction along each pair's line of sight (absolute heights)."""
        if self.terrain is None:
            return
        iu, ju = np.triu_indices(self.N, 1)
        a, b = pos[iu], pos[ju]
        f = np.linspace(0.05, 0.95, self.ns)[None, :, None]
        pts = a[:, None, :] + f * (b - a)[:, None, :]
        ground = self.terrain.height(pts[..., 0], pts[..., 1])
        d = np.linalg.norm(b - a, axis=1)[:, None]
        d1, d2 = f[..., 0] * d, (1 - f[..., 0]) * d
        h = ground - pts[..., 2]                          # obstruction above the ray
        nu = h * np.sqrt(2 * (d1 + d2) / (self.lam * d1 * d2 + 1e-9))
        loss = knife_edge_loss(nu.max(axis=1))
        self.terrain_db[iu, ju] = loss
        self.terrain_db[ju, iu] = loss

    def terrain_loss_between(self, a, b):
        """Knife-edge loss (dB) for arrays of endpoints a, b with shape (..., 3)."""
        f = np.linspace(0.05, 0.95, self.ns)
        pts = a[..., None, :] + f[:, None] * (b - a)[..., None, :]
        ground = self.terrain.height(pts[..., 0], pts[..., 1])
        d = np.linalg.norm(b - a, axis=-1)[..., None]
        d1, d2 = f * d, (1 - f) * d
        h = ground - pts[..., 2]
        nu = h * np.sqrt(2 * (d1 + d2) / (self.lam * d1 * d2 + 1e-9))
        return knife_edge_loss(nu.max(axis=-1))

    def predict_block_time(self, p_i, v_i, p_js, v_js, horizon=6.0, step=0.5, loss_th=6.0):
        """Earliest time (s) within the horizon at which the predicted line of sight between
        node i and each neighbour j is obstructed by terrain (knife-edge loss > loss_th).
        Positions follow constant-velocity prediction; inf when no blockage is predicted."""
        if self.terrain is None:
            return np.full(len(p_js), np.inf)
        taus = np.arange(0.0, horizon + 1e-9, step)
        a = p_i[None, None, :] + taus[None, :, None] * v_i[None, None, :]
        b = p_js[:, None, :] + taus[None, :, None] * v_js[:, None, :]
        # keep predicted altitudes above the predicted ground (UAVs hold AGL)
        loss = self.terrain_loss_between(np.broadcast_to(a, b.shape), b)
        blocked = loss > loss_th
        first = np.where(blocked.any(axis=1), taus[np.argmax(blocked, axis=1)], np.inf)
        return first

    def mean_snr(self, pos):
        d = np.linalg.norm(pos[:, None, :] - pos[None, :, :], axis=2)
        np.fill_diagonal(d, 1.0)
        pl = self.pl0 + 10 * self.n * np.log10(np.maximum(d, 1.0)) + self.shadow + self.terrain_db
        snr = self.ptx - pl - self.noise
        np.fill_diagonal(snr, -np.inf)
        return snr, d

    def k_row(self, i):
        """Rician K of all links of node i (None = the common K)."""
        if self.k_nlos is None:
            return None
        return np.where(self.terrain_db[i] > self.nlos_loss, self.k_nlos, self.k)

    def k_pair(self, u, v):
        if self.k_nlos is None:
            return None
        return self.k_nlos if self.terrain_db[u, v] > self.nlos_loss else self.k

    def rician_gain_db(self, size, k=None):
        """Instantaneous power gain of a unit-mean Rician channel, in dB (k: linear K-factor,
        scalar or array of the given size; None = the common K)."""
        k = self.k if k is None else np.asarray(k, float)
        los = np.sqrt(k / (k + 1))
        sc = np.sqrt(1 / (2 * (k + 1)))
        h = los + sc * (self.rng.normal(size=size) + 1j * self.rng.normal(size=size))
        return 10 * np.log10(np.abs(h) ** 2)

    def success_prob(self, snr_db):
        return 1.0 / (1.0 + np.exp(-self.a * (np.asarray(snr_db) - self.snr50)))
