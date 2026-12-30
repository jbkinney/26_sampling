"""Shared model coordinates and plot settings for the figure notebooks."""

from pathlib import Path

from fujisampler import gb1_p_bound
from fujisampler._cgf import log_partition, psi_1, psi_2

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfFile
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle
import shapely
from scipy.special import logit
import numpy as np
from PIL import Image as PILImage

FIGS = Path(__file__).resolve().parent
CACHE = FIGS / "cache"
RAW = FIGS / "raw"
GB1_WT_ENERGY = np.array([1.3351635652561282, -7.305691319989728])
GB1_KT = 1.9872036e-3 * 297.0
GB1_FULL = (-100, 300)
GB1_ZOOM = (-20, 10)
GB1_BOX = (-18.0, 8.0)
# Bands follow the benchmark task order (i, ii, iii).
GB1_BANDS = [(0.0, 0.02, "C9", "i"), (0.25, 0.75, "C6", "ii"),
             (0.98, 1.0, "C2", "iii")]
LAC_REGIONS = [(-6.0, -3.0), (-1.5, 1.5), (3.0, 6.0), (7.5, 10.5)]
# Fig. 4 benchmark targets. GB1 targets are in absolute (binding, folding) energies.
LAC_MEAN_BENCHMARK = {"i": 0, "ii": 4, "iii": 8}
GB1_MEAN_GRID = np.linspace(-60, 260, 8)
GB1_MEAN_BENCHMARK = {
    "i": (GB1_MEAN_GRID[3], GB1_MEAN_GRID[3]),
    "ii": (GB1_MEAN_GRID[2], GB1_MEAN_GRID[2]),
    "iii": (GB1_MEAN_GRID[1], GB1_MEAN_GRID[2]),
}
# Raster/vector split. The dense data layers (hexbin tilings, histogram bars, and
# heat maps) are rasterized inside the PDF, because drawing them as thousands of
# individual vector paths makes the assembled figures slow to open and redraw.
# Everything else -- axes, ticks, labels, region outlines, the accessible
# boundary, markers, and all text -- stays vector, so the exports remain
# editable in Illustrator and print sharply.
RASTER_DPI = 450          # resolution of the rasterized layers only
HEX_STYLE = dict(linewidths=0, edgecolors="face", rasterized=True)
HIST_STYLE = dict(rasterized=True)
# Matplotlib refuses to rasterize a contour set artist by artist (it warns and
# ignores the request), so heat maps drawn with contourf are instead placed below
# RASTER_ZORDER and rasterized by the axes. Artists at or above that zorder,
# including everything drawn on top of the heat maps, stay vector.
RASTER_ZORDER = 0
HEATMAP_ZORDER = RASTER_ZORDER - 2
BOUNDARY_STYLE = dict(color="C3", ls="--", lw=0.6)
P_BOUND_CMAP = LinearSegmentedColormap.from_list("p_bound", ["white", "0.75"])


def _keep_pdf_images_in_rgb():
    """Stop the PDF backend from writing rasterized layers as indexed images.

    Matplotlib converts a rasterized layer holding 256 or fewer distinct RGB
    values into an /Indexed colorspace with a palette, which saves space but
    which Illustrator renders incorrectly: every pixel takes a single palette
    color. That hits exactly the layers whose variation lives in the alpha
    channel rather than in RGB -- the eight histograms of Fig. 3A and the
    hexbin bands drawn with alpha_cmap -- turning each panel one flat color.
    Reporting "too many colors" for the duration of the write keeps the backend
    on its plain, flate-compressed /DeviceRGB path. Remove this once Illustrator
    reads indexed images correctly.
    """
    original = PdfFile._writeImg
    if getattr(original, "_keeps_rgb", False):
        return

    def _write_img(self, data, id, smask=None):
        getcolors = PILImage.Image.getcolors
        PILImage.Image.getcolors = lambda self, maxcolors=256: None
        try:
            return original(self, data, id, smask)
        finally:
            PILImage.Image.getcolors = getcolors

    _write_img._keeps_rgb = True
    PdfFile._writeImg = _write_img


_keep_pdf_images_in_rgb()


def use_style():
    plt.style.use(FIGS / "paper.mplstyle")
    plt.rcParams["pdf.fonttype"] = 42


def save_panel(fig, name):
    path = RAW / f"{name}.pdf"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=RASTER_DPI)
    print(f"Saved {path.relative_to(FIGS)}")
    plt.show()
    plt.close(fig)


def cached(name, compute, regenerate=False):
    """Regenerate when requested or when a fresh checkout has no cache."""
    path = CACHE / f"{name}.npz"
    if regenerate or not path.exists():
        CACHE.mkdir(exist_ok=True)
        np.savez(path, **compute())
    with np.load(path) as data:
        return dict(data)


def random_traits(theta, n, seed):
    """Score sequences drawn uniformly from the full alphabet at each position."""
    rng = np.random.default_rng(seed)
    length, alphabet_size = theta[0].shape
    chars = rng.integers(0, alphabet_size, size=(n, length))
    values = [matrix[np.arange(length), chars].sum(axis=1) for matrix in theta]
    return np.stack(values, axis=-1)


def hue_ramp(n, lightness=62.0, chroma=56.0, hue_range=(290.0, 25.0)):
    """Return *n* colors that sweep hue at constant lightness and chroma.

    Sampling a conventional colormap gives colors of wildly different
    lightness: turbo, for instance, spans relative luminance 0.18 to 0.86, so
    its yellows have almost no contrast against a white page while its blues
    are nearly black. Here color marks identity rather than magnitude, so the
    sweep is made in CIELAB instead: only the hue angle varies, which holds
    contrast against white and apparent saturation fixed across the whole
    series. The default hue range runs blue to red, matching the left-to-right
    order of the GB1 target grid. L*=62 sits close to the lightness of the Set2
    colors used for the one-trait panels. C*=56 takes 15 of the 36 hues just
    outside the sRGB gamut, and clipping them to the boundary is part of what
    makes the series vivid; the luminance spread still comes to 0.07, against
    turbo's 0.68. Raise or lower the chroma for a bolder or more muted series.
    """
    hue = np.deg2rad(np.linspace(*hue_range, n))
    a, b = chroma * np.cos(hue), chroma * np.sin(hue)
    fy = np.full(n, (lightness + 16) / 116)
    fx, fz = fy + a / 500, fy - b / 200

    def inverse(t):                      # CIELAB's f^-1, D65 white point
        return np.where(t > 6 / 29, t ** 3, 3 * (6 / 29) ** 2 * (t - 4 / 29))

    xyz = np.stack([0.95047 * inverse(fx), inverse(fy), 1.08883 * inverse(fz)], axis=-1)
    to_rgb = np.array([[3.2404542, -1.5371385, -0.4985314],
                       [-0.9692660, 1.8760108, 0.0415560],
                       [0.0556434, -0.2040259, 1.0572252]])
    linear = np.clip(xyz @ to_rgb.T, 0, 1)
    return np.where(linear <= 0.0031308, 12.92 * linear,
                    1.055 * linear ** (1 / 2.4) - 0.055)


def alpha_cmap(color):
    rgba = plt.matplotlib.colors.to_rgba(color)
    return LinearSegmentedColormap.from_list("density", [(*rgba[:3], 0.0), rgba])


def lac_axis(ax, landscape):
    lo, hi = landscape.phi_min, landscape.phi_max
    pad = (hi - lo) / 16
    ax.set(xlim=(lo - pad, hi + pad), xlabel="activity", ylabel="density")
    for value in (lo, hi):
        ax.axvline(value, **BOUNDARY_STYLE)


def trait_matrices(landscape):
    """Access the dense matrices for the two bundled landscapes in FujiSampler 0.1.0."""
    return [landscape._theta] if landscape.K == 1 else landscape._thetas


def gb1_zoom_box(ax):
    """Outline the zoomed energy range on the full GB1 axes."""
    side = GB1_ZOOM[1] - GB1_ZOOM[0]
    ax.add_patch(Rectangle((GB1_ZOOM[0], GB1_ZOOM[0]), side, side,
                           ec="black", lw=0.5, fill=False, zorder=6))


def gb1_background(ax, landscape, limits, star_scale=1.0):
    """Shared energy axes and binding-probability background.

    ``star_scale`` multiplies the area of the wild-type star, for panels drawn
    smaller than the standard 3.4 in width.
    """
    coords = np.linspace(*limits, 200)
    binding, folding = np.meshgrid(coords, coords)
    with np.errstate(over="ignore"):
        probability = gb1_p_bound(np.stack((binding, folding), axis=-1), kT=GB1_KT)
    ax.set_rasterization_zorder(RASTER_ZORDER)
    ax.contourf(coords, coords, probability, levels=np.linspace(0, 1, 21),
                cmap=P_BOUND_CMAP, zorder=HEATMAP_ZORDER)
    boundary = landscape.boundary() + GB1_WT_ENERGY
    closed = np.vstack((boundary, boundary[0]))
    ax.plot(*closed.T, **BOUNDARY_STYLE, zorder=5)
    ax.scatter(*GB1_WT_ENERGY, marker="*", s=70 * star_scale,
               color="yellow", edgecolor="black",
               linewidth=0.4, zorder=10)
    ax.set(xlim=limits, ylim=limits, xlabel="binding energy (kcal/mol)",
           ylabel="folding energy (kcal/mol)", aspect="equal")
    if limits == GB1_FULL:
        ax.set(xticks=np.arange(-100, 301, 100), yticks=np.arange(-100, 301, 100))


def gb1_region(lo, hi, step=0.001):
    """Approximate a GB1 probability band by a polygon in WT-relative energies.

    The second derivative of binding energy along a contour has magnitude
    at most 1/(4 kT). Linear interpolation errs by at most step**2/(32 kT).
    """
    lower, upper = GB1_BOX
    folding = np.linspace(lower, upper, int(np.ceil((upper - lower) / step)) + 1)

    def contour(p):
        if p == 0 or p == 1:
            x = upper if p == 0 else lower
            return np.array([[x, lower], [x, upper]])
        binding = -GB1_KT * (logit(p) + np.logaddexp(0, folding / GB1_KT))
        return np.column_stack((binding, folding))

    vertices = np.vstack((contour(lo), contour(hi)[::-1]))
    assert np.all((lower <= vertices) & (vertices <= upper))
    return vertices - GB1_WT_ENERGY


def gb1_seed(region, n_candidates=100_000, seed=0):
    """Use the first random point in the polygon to seed Bridson placement."""
    rng = np.random.default_rng(seed)
    candidates = rng.uniform(*GB1_BOX, size=(2, n_candidates)).T - GB1_WT_ENERGY
    polygon = shapely.Polygon(region)
    shapely.prepare(polygon)
    return next(phi for phi in candidates if shapely.intersects_xy(polygon, *phi))


def draw_gb1_spanning(landscape, placement):
    """Draw the three GB1 bands using the placement settings of Fig. S2."""
    payload = {}
    for i, (lo, hi, _, _) in enumerate(GB1_BANDS):
        region = gb1_region(lo, hi)
        if placement == "grid":
            options = dict(spacing=1.5, phi_low=GB1_BOX[0] - GB1_WT_ENERGY,
                           phi_high=GB1_BOX[1] - GB1_WT_ENERGY)
        else:
            phi_init = gb1_seed(region)
            options = dict(phi_init=phi_init, time_budget_s=10, n_candidates=100, seed=42)
            options.update(dict(relative_spacing=0.5, resolution=1.0)
                           if placement == "adaptive_bridson" else dict(spacing=1.5))

        sampler = landscape.region_spanning_sampler(region=region, method=placement, **options)
        payload[f"energy_{i}"] = sampler.sample(100_000, seed=0).phi + GB1_WT_ENERGY
        payload[f"targets_{i}"] = sampler.targets + GB1_WT_ENERGY
        payload[f"efficiency_{i}"] = sampler.last_efficiency
    return payload


def gb1_region_contours(ax, landscape):
    """Draw the band outlines and return positions for their task annotations."""
    accessible = shapely.MultiPoint(landscape.boundary() + GB1_WT_ENERGY).convex_hull
    positions = []
    for lo, hi, _, _ in GB1_BANDS:
        polygon = shapely.Polygon(gb1_region(lo, hi) + GB1_WT_ENERGY)
        band = accessible.intersection(polygon)
        outline = band.simplify(0.001).exterior
        ax.plot(*outline.xy, color="black", lw=0.3, zorder=2)
        y = band.bounds[1] + 0.05
        row = band.intersection(shapely.LineString([(x, y) for x in GB1_BOX]))
        positions.append((row.centroid.x, y + 1))
    return positions
