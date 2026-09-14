"""Stage 1 -- non-dimensionalisation.

Dimensional, quasi-steady, linear drag:

    u u_x + v u_y - f v + (1/rho0) P_x + gamma u = 0
    u v_x + v v_y + f u + (1/rho0) P_y + gamma v = 0

With x = L0 x~, u = U0 u~, P = Pbar(t) + P0 P~, dividing through by f0 U0:

    Ro (u~ u~_x~ + v~ u~_y~) - F~ v~ + Pi P~_x~ + E~ u~ = 0
    Ro (u~ v~_x~ + v~ v~_y~) + F~ u~ + Pi P~_y~ + E~ v~ = 0

    Ro = U0 / (f0 L0)          advection / Coriolis
    Pi = P0 / (rho0 f0 U0 L0)  pressure gradient / Coriolis
    E~ = gamma / f0            drag / Coriolis
    F~ = f / f0                1 on an f-plane, otherwise a known function of latitude

Two scaling choices that are not free:

  * u and v share ONE velocity scale. Scaling the components separately would
    destroy the rotational symmetry of the Coriolis term, which mixes them.
  * x and y share ONE length scale, for the same reason.

P has its per-snapshot domain mean removed before scaling. The equations contain
only grad P, so the absolute level is a gauge freedom the physics cannot determine
-- removing it is the honest formulation, not a convenience. Consequence: pressure
is scored as an anomaly throughout, and the absolute level is out of scope.
u and v are NOT mean-removed: the equations are not invariant under adding a
constant to the wind.
"""
from __future__ import annotations
import json
from dataclasses import dataclass, asdict
import numpy as np
from .config import OMEGA, EARTH_R, RHO0, LAT0, LON0
from . import geometry as G


@dataclass(frozen=True)
class Scales:
    L0: float          # m, domain half-width
    U0: float          # m/s, pooled component RMS of the wind
    P0: float          # Pa, std of the per-snapshot pressure anomaly
    f0: float          # 1/s, Coriolis at domain centre
    lat0: float
    lon0: float
    rho0: float = RHO0

    # ---- nondimensional groups
    @property
    def Ro(self) -> float:
        return self.U0 / (self.f0 * self.L0)

    @property
    def Pi(self) -> float:
        return self.P0 / (self.rho0 * self.f0 * self.U0 * self.L0)

    @property
    def beta_tilde(self) -> float:
        return G.beta(self.lat0) * self.L0 / self.f0

    @property
    def T0(self) -> float:
        return 1.0 / self.f0

    def E_tilde(self, gamma: float) -> float:
        return gamma / self.f0

    def gamma_from_E(self, E_tilde: float) -> float:
        return E_tilde * self.f0

    # ---- construction
    @classmethod
    def from_fields(cls, u, v, msl, lat, lon, lat0=LAT0, lon0=LON0):
        x, y = G.tangent_plane_xy(lat[:, None], lon[None, :], lat0, lon0)
        L0 = 0.5 * max(float(np.ptp(x)), float(np.ptp(y)))
        U0 = float(np.sqrt(np.mean(u ** 2 + v ** 2) / 2.0))
        P_anom = msl - msl.mean(axis=(-2, -1), keepdims=True)
        P0 = float(P_anom.std())
        return cls(L0=L0, U0=U0, P0=P0, f0=float(G.coriolis(lat0)),
                   lat0=float(lat0), lon0=float(lon0))

    # ---- coordinates
    def xy_nd(self, lat, lon):
        """Tangent-plane coordinates scaled to roughly [-1, 1]."""
        x, y = G.tangent_plane_xy(lat, lon, self.lat0, self.lon0)
        return x / self.L0, y / self.L0

    def lat_from_ynd(self, y_nd):
        return self.lat0 + np.rad2deg(y_nd * self.L0 / EARTH_R)

    # ---- fields
    def to_nd(self, u, v, msl):
        P_anom = msl - msl.mean(axis=(-2, -1), keepdims=True)
        return u / self.U0, v / self.U0, P_anom / self.P0

    def from_nd(self, u_nd, v_nd, P_nd, P_mean=0.0):
        return u_nd * self.U0, v_nd * self.U0, P_nd * self.P0 + P_mean

    # ---- persistence
    def to_json(self, path):
        d = asdict(self)
        d["derived"] = {"Ro": self.Ro, "Pi": self.Pi, "beta_tilde": self.beta_tilde,
                        "T0_s": self.T0}
        Pathlike = str(path)
        with open(Pathlike, "w") as fh:
            json.dump(d, fh, indent=2)

    @classmethod
    def from_json(cls, path):
        d = json.loads(open(path).read())
        d.pop("derived", None)
        return cls(**d)
