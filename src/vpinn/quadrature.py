"""Element decomposition and Gauss-Legendre quadrature, shared by Stages 4-6.

The strong form evaluates its residual pointwise AT THESE SAME POINTS, and the weak
form integrates against them. Sharing one point set means the only difference
between the two methods is the projection -- not the sampling, not the count. That
is what makes the comparison attributable.

A boundary strip one element wide is excluded for BOTH methods. Compactly supported
test functions leave the outermost strip effectively unconstrained, so a weak form
that quietly declines to impose physics where the model is worst would beat a strong
form that does not. Masking the same strip from both removes that confound.
"""
from __future__ import annotations
import numpy as np


def elements(x_range, y_range, nx, ny):
    """Uniform element grid. Returns (n_elem, 2, 2): [[x0,x1],[y0,y1]] per element."""
    xe = np.linspace(*x_range, nx + 1)
    ye = np.linspace(*y_range, ny + 1)
    out = []
    for i in range(nx):
        for j in range(ny):
            out.append([[xe[i], xe[i + 1]], [ye[j], ye[j + 1]]])
    return np.asarray(out), (nx, ny)


def interior_mask(nx, ny, strip=1):
    """True for elements at least `strip` elements away from the domain edge."""
    m = np.zeros((nx, ny), bool)
    m[strip:nx - strip, strip:ny - strip] = True
    return m.ravel()


def gauss_points(elems, n_quad):
    """Tensor-product Gauss-Legendre nodes and weights on each element.

    Returns points (n_elem, n_quad^2, 2), weights (n_elem, n_quad^2) already scaled
    by the element Jacobian, and the reference nodes (for the weak-form basis).
    """
    xi, w = np.polynomial.legendre.leggauss(n_quad)
    XI, ET = np.meshgrid(xi, xi, indexing="ij")
    WW = (w[:, None] * w[None, :]).ravel()
    ref = np.column_stack([XI.ravel(), ET.ravel()])

    pts = np.empty((len(elems), n_quad ** 2, 2))
    wts = np.empty((len(elems), n_quad ** 2))
    for e, ((x0, x1), (y0, y1)) in enumerate(elems):
        hx, hy = 0.5 * (x1 - x0), 0.5 * (y1 - y0)
        pts[e, :, 0] = 0.5 * (x0 + x1) + hx * ref[:, 0]
        pts[e, :, 1] = 0.5 * (y0 + y1) + hy * ref[:, 1]
        wts[e] = WW * hx * hy
    return pts, wts, ref


def build(x_range, y_range, nx=6, ny=6, n_quad=3, strip=1):
    """Convenience: interior elements only, flattened collocation set."""
    elems, (nx, ny) = elements(x_range, y_range, nx, ny)
    keep = interior_mask(nx, ny, strip)
    pts, wts, ref = gauss_points(elems[keep], n_quad)
    return dict(elems=elems[keep], points=pts, weights=wts, ref=ref,
                flat=pts.reshape(-1, 2), n_elem=int(keep.sum()), n_quad=n_quad,
                shape=(nx, ny), kept=keep)
