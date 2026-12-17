"""Inflated-surface brain plots.

``plot_brain`` is adapted from the seeg2bids-pipeline 4-view renderer:
https://github.com/greydongilmore/seeg2bids-pipeline
"""

from __future__ import annotations

import os

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.font_manager import FontProperties
from matplotlib.colors import (
    BoundaryNorm,
    LinearSegmentedColormap,
    ListedColormap,
    Normalize,
    to_rgba,
)
from matplotlib import colors
from mne import read_surface
from mne.label import _read_annot
from mne.surface import read_curvature
from mne.utils import get_subjects_dir, run_subprocess
from nilearn.image import load_img
from nilearn.surface import vol_to_surf

EPSILON = 1e-12


def normalize_v3(arr):
    lens = np.sqrt(arr[:, 0] ** 2 + arr[:, 1] ** 2 + arr[:, 2] ** 2)
    arr[:, 0] /= lens + EPSILON
    arr[:, 1] /= lens + EPSILON
    arr[:, 2] /= lens + EPSILON
    return arr


def normal_vectors(vertices, faces):
    tris = vertices[faces]
    n = np.cross(tris[::, 1] - tris[::, 0], tris[::, 2] - tris[::, 0])
    return normalize_v3(n)


def frustum(left, right, bottom, top, znear, zfar):
    m = np.zeros((4, 4), dtype=np.float32)
    m[0, 0] = +2.0 * znear / (right - left)
    m[1, 1] = +2.0 * znear / (top - bottom)
    m[2, 2] = -(zfar + znear) / (zfar - znear)
    m[0, 2] = (right + left) / (right - left)
    m[2, 1] = (top + bottom) / (top - bottom)
    m[2, 3] = -2.0 * znear * zfar / (zfar - znear)
    m[3, 2] = -1.0
    return m


def perspective(fovy, aspect, znear, zfar):
    h = np.tan(0.5 * np.radians(fovy)) * znear
    w = h * aspect
    return frustum(-w, w, -h, h, znear, zfar)


def translate(x, y, z):
    return np.array(
        [[1, 0, 0, x], [0, 1, 0, y], [0, 0, 1, z], [0, 0, 0, 1]], dtype=float
    )


def xrotate(theta):
    t = np.pi * theta / 180
    c, s = np.cos(t), np.sin(t)
    return np.array(
        [[1, 0, 0, 0], [0, c, -s, 0], [0, s, c, 0], [0, 0, 0, 1]], dtype=float
    )


def yrotate(theta):
    t = np.pi * theta / 180
    c, s = np.cos(t), np.sin(t)
    return np.array(
        [[c, 0, s, 0], [0, 1, 0, 0], [-s, 0, c, 0], [0, 0, 0, 1]], dtype=float
    )


def zrotate(theta):
    t = np.pi * theta / 180
    c, s = np.cos(t), np.sin(t)
    return np.array(
        [[c, -s, 0, 0], [s, c, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=float
    )


def shading_intensity(vertices, faces, light=np.array([0, 0, 1]), shading=0.7):
    face_normals = normal_vectors(vertices, faces)
    intensity = np.dot(face_normals, light)
    intensity[np.isnan(intensity)] = 1
    intensity = (1 - shading) + shading * (intensity - np.min(intensity)) / (
        (np.percentile(intensity, 80) - np.min(intensity))
    )
    intensity[intensity > 1] = 1
    return intensity


def _label_border_vertices(faces, scalars):
    """Vertices on the border of a labeled region (MNE-version compatible)."""
    try:
        from mne.surface import _mesh_borders
        return _mesh_borders(faces, scalars)
    except ImportError:
        from mne.surface import mesh_edges
        adj = mesh_edges(faces)
        labeled = scalars != 0
        border = np.zeros(scalars.shape[0], dtype=bool)
        for v in np.flatnonzero(labeled):
            if np.any(~labeled[adj[v].indices]):
                border[v] = True
        return np.flatnonzero(border)


def _as_cmap(cmap, start=0.0, end=1.0, n=128):
    if isinstance(cmap, colors.Colormap):
        return cmap
    if isinstance(cmap, list):
        return ListedColormap(cmap)
    if isinstance(cmap, str) and cmap.startswith("#"):
        return LinearSegmentedColormap.from_list(
            "hex_cmap", ["#f0f0f0", cmap], N=n
        )
    base = plt.get_cmap(cmap)
    return ListedColormap(base(np.linspace(start, end, n)))


def _face_agg(face_verts, how="mean"):
    """Aggregate per-face vertex values. ``mean`` = mean of nonzero vertices."""
    if how == "max":
        return np.max(face_verts, axis=1)
    if how == "mean":
        nonzero = face_verts != 0
        counts = np.sum(nonzero, axis=1)
        sums = np.sum(np.where(nonzero, face_verts, 0.0), axis=1)
        out = np.zeros(face_verts.shape[0], dtype=np.float64)
        ok = counts > 0
        out[ok] = sums[ok] / counts[ok]
        return out
    raise ValueError(f"unknown face aggregation: {how}")


def _overlay_boundary_edges(faces, kept_face_idx):
    """Return (n, 2) vertex-index pairs on the boundary of significant faces.

    An edge is kept if it is shared by one significant and one non-significant
    face (or is a mesh boundary edge of a significant face).
    """
    kept_idx = np.asarray(kept_face_idx, dtype=int)
    if kept_idx.size == 0:
        return np.zeros((0, 2), dtype=int)
    n_faces = faces.shape[0]
    sig = np.zeros(n_faces, dtype=bool)
    sig[kept_idx] = True

    from collections import defaultdict

    edge_to_faces = defaultdict(list)
    for fi, tri in enumerate(faces):
        a, b, c = int(tri[0]), int(tri[1]), int(tri[2])
        for e in ((a, b), (b, c), (c, a)):
            key = (e[0], e[1]) if e[0] < e[1] else (e[1], e[0])
            edge_to_faces[key].append(fi)

    edges = []
    for key, nbrs in edge_to_faces.items():
        n_sig = sum(1 for fi in nbrs if sig[fi])
        if n_sig == 0:
            continue
        # Cluster silhouette: sig on one side, non-sig (or open) on the other.
        if n_sig < len(nbrs) or len(nbrs) == 1:
            edges.append(key)
    if not edges:
        return np.zeros((0, 2), dtype=int)
    return np.asarray(edges, dtype=int)


def _view_mvp(view):
    return (
        perspective(25, 1, 1, 100)
        @ translate(0, 0, -3 - (view[2] > 0) * 1)
        @ xrotate(-90)
        @ zrotate(180)
        @ zrotate(view[0])
        @ yrotate(view[1])
        @ xrotate(view[2])
    )


def _project_vertices_xy(vertices, view):
    """Project mesh vertices to 2D view coordinates (same transform as faces)."""
    mvp = _view_mvp(view)
    v = np.c_[vertices, np.ones(len(vertices))] @ mvp.T
    v /= v[:, 3].reshape(-1, 1)
    return v[:, :2], v[:, 2]


VIEW_STRINGS = {
    "lh": {
        "lateral": (-90, 0, 0),
        "medial": (90, 0, 0),
        "rostral": (0, 0, 0),
        "caudal": (180, 0, 0),
        "dorsal": (180, 0, 90),
        "ventral": (0, 0, 90),
    },
    "rh": {
        "lateral": (90, 0, 0),
        "medial": (-90, 0, 0),
        "rostral": (0, 0, 0),
        "caudal": (180, 0, 0),
        "dorsal": (180, 0, 90),
        "ventral": (0, 0, 90),
    },
}


def _project_mesh(vertices, faces, face_colors, view, brain_alpha=1):
    """Return projected triangles, shaded colors and their original face indices."""
    light = np.array([0, 0, 1, 1]) @ zrotate(view[0]) @ yrotate(view[1]) @ xrotate(
        view[2]
    )
    intensity = shading_intensity(vertices, faces, light=light[:3], shading=0.7)
    fcolor = np.asarray(face_colors, dtype=np.float64).copy()
    fcolor[:, 0] *= intensity
    fcolor[:, 1] *= intensity
    fcolor[:, 2] *= intensity
    np.clip(fcolor[:, :3], 0.0, 1.0, out=fcolor[:, :3])
    # Opaque faces unless an intentional brain_alpha < 1 is requested.
    fcolor[:, 3] = 1.0 if brain_alpha >= 1.0 else float(brain_alpha)
    xy, z = _project_vertices_xy(vertices, view)
    t = xy[faces]
    z_faces = -z[faces].mean(axis=1)
    zorder = np.argsort(z_faces)
    return t[zorder, :], fcolor[zorder, :], zorder


def _visible_segments_xy(xy, z, segments, grid=384, z_slack=0.02):
    """Discard projected line segments whose midpoints lie behind the surface."""
    if not len(segments):
        return None
    # Coarse front-most z-buffer from all mesh vertices (smaller z = closer).
    g = int(grid)
    zbuf = np.full((g, g), np.inf, dtype=np.float64)
    gx = np.clip(((xy[:, 0] + 1.0) * 0.5 * (g - 1)).astype(int), 0, g - 1)
    gy = np.clip(((xy[:, 1] + 1.0) * 0.5 * (g - 1)).astype(int), 0, g - 1)
    order = np.argsort(-z)  # far → near so nearer samples overwrite
    zbuf[gy[order], gx[order]] = z[order]
    padded = np.pad(zbuf, 1, constant_values=np.inf)
    zbuf = np.minimum(
        zbuf,
        np.minimum(
            np.minimum(padded[1:-1, :-2], padded[1:-1, 2:]),
            np.minimum(padded[:-2, 1:-1], padded[2:, 1:-1]),
        ),
    )

    mid = segments.mean(axis=1)
    mx = np.clip(((mid[:, 0] + 1.0) * 0.5 * (g - 1)).astype(int), 0, g - 1)
    my = np.clip(((mid[:, 1] + 1.0) * 0.5 * (g - 1)).astype(int), 0, g - 1)
    visible = mid[:, 2] <= zbuf[my, mx] + z_slack
    return segments[visible, :, :2] if np.any(visible) else None


def _front_faces(xy, faces):
    """Front-facing triangles in this projection have positive signed area."""
    a = xy[faces[:, 0]]
    b = xy[faces[:, 1]]
    c = xy[faces[:, 2]]
    signed = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (
        c[:, 0] - a[:, 0]
    )
    return signed > 0


def _parcel_segments_xy(vertices, faces, labels, view):
    """Trace boundaries between vertex labels without recoloring the mesh."""
    labels = np.asarray(labels)
    if labels.shape != (len(vertices),):
        raise ValueError("Parcellation must have one label per surface vertex")
    xy, z = _project_vertices_xy(vertices, view)
    triangles = faces[_front_faces(xy, faces)]
    values = labels[triangles]
    crossed = values != np.roll(values, -1, axis=1)
    counts = crossed.sum(axis=1)
    xyz = np.column_stack((xy, z))

    # Two parcels: connect the midpoints of the two edges that change label.
    # Three parcels: join each such midpoint to the triangle's center.
    pieces = []
    for count in (2, 3):
        selected = counts == count
        points = xyz[triangles[selected]]
        mids = (points + np.roll(points, -1, axis=1)) / 2
        if count == 2:
            pieces.append(mids[crossed[selected]].reshape(-1, 2, 3))
        else:
            centers = np.repeat(points.mean(axis=1), 3, axis=0)
            pieces.append(np.stack((mids.reshape(-1, 3), centers), axis=1))
    return _visible_segments_xy(xy, z, np.concatenate(pieces))


def _draw_parcel_numbers(ax, collection, face_labels, colors):
    """Place each visible atlas ID inside its parcel, favoring unpainted cortex."""
    from matplotlib import patheffects
    from scipy.ndimage import distance_transform_edt, find_objects

    # Render an ID buffer in the exact same paint order as the inflated surface.
    # Exclude triangles straddling a border so labels stay inside the outlines.
    ids = face_labels[:, 0]
    interior = np.all(face_labels == ids[:, None], axis=1)
    encoded = np.zeros_like(colors)
    encoded[:, 0] = np.where(interior, ids, 0) / 255.0
    encoded[:, 1] = colors[:, 0] != colors[:, 1]  # colored overlay vs grey cortex
    encoded[:, 3] = 1
    collection.set_color(encoded)
    fig = ax.figure
    fig.canvas.draw()
    pixels = np.asarray(fig.canvas.buffer_rgba())
    parcel = np.where(pixels[:, :, 2] == 0, pixels[:, :, 0], 0)
    overlay = pixels[:, :, 1] != 0
    collection.set_color(colors)

    for number, box in enumerate(find_objects(parcel), start=1):
        if box is None:
            continue
        region = parcel[box] == number
        # The largest inscribed circle works even for concave or split parcels.
        for area in (region & ~overlay[box], region):
            distance = distance_transform_edt(np.pad(area, 1))[1:-1, 1:-1]
            row, col = np.unravel_index(distance.argmax(), distance.shape)
            radius = distance[row, col] * 72 / fig.dpi
            size = min(5.5, 1.3 * radius)
            if size >= 2:
                break
        else:  # a sliver at the silhouette, too narrow for legible digits
            continue
        x = (box[1].start + col + 0.5) / parcel.shape[1]
        y = 1 - (box[0].start + row + 0.5) / parcel.shape[0]
        fig.text(
            x, y, str(number),
            ha="center", va="center", fontsize=size, color="white",
            path_effects=[patheffects.withStroke(linewidth=0.6, foreground="black")],
        )


def _outline_segments_xy(
    vertices, faces, outline_edges, view, grid=384, z_slack=0.02
):
    """Project visible cluster boundary edges to 2D segments (depth-culled)."""
    if outline_edges is None:
        return None
    edges = np.asarray(outline_edges)
    if edges.size == 0:
        return None
    xy, z = _project_vertices_xy(vertices, view)
    front_face = _front_faces(xy, faces)

    # Map each outline edge → neighboring face ids (built only for outline edges).
    face_edges = np.stack(
        [
            np.sort(faces[:, [0, 1]], axis=1),
            np.sort(faces[:, [1, 2]], axis=1),
            np.sort(faces[:, [2, 0]], axis=1),
        ],
        axis=1,
    ).reshape(-1, 2)
    face_ids = np.repeat(np.arange(len(faces)), 3)
    # Keep only rows for outline edge keys.
    e_sorted = np.sort(edges, axis=1)
    # Hash edges to match: pack two ints into one key.
    def _pack(e2):
        return e2[:, 0].astype(np.int64) * (np.int64(faces.max()) + 1) + e2[:, 1].astype(
            np.int64
        )

    outline_keys = _pack(e_sorted)
    face_keys = _pack(face_edges)
    # For each outline edge, front-facing if any incident face is front-facing.
    key_to_front = {}
    for k, fi in zip(face_keys, face_ids):
        if front_face[fi]:
            key_to_front[int(k)] = True
    front_edge = np.array(
        [key_to_front.get(int(k), False) for k in outline_keys], dtype=bool
    )

    segments = np.column_stack((xy, z))[edges[front_edge]]
    return _visible_segments_xy(xy, z, segments, grid, z_slack)


def _add_outline_lines(ax, segments, color="black", linewidth=0.55):
    if segments is None or len(segments) == 0:
        return None
    lc = LineCollection(
        segments,
        colors=color,
        linewidths=linewidth,
        antialiased=True,
        zorder=10,
        capstyle="round",
        joinstyle="round",
    )
    ax.add_collection(lc)
    return lc


def _draw_mesh_view(
    fig,
    rect,
    vertices,
    faces,
    face_colors,
    view,
    brain_alpha=1,
    ylim=(-0.6, 0.6),
    outline_edges=None,
    outline_linewidth=0.55,
):
    """Draw one shaded mesh view into fig at rect = [left, bottom, width, height]."""
    t, c, _ = _project_mesh(vertices, faces, face_colors, view, brain_alpha)
    ax = fig.add_axes(
        rect,
        xlim=[-1, +1],
        ylim=list(ylim),
        frameon=False,
        aspect=1,
        xticks=[],
        yticks=[],
        label="mesh",
    )
    collection = PolyCollection(
        t, closed=True, antialiased=False, facecolor=c, edgecolor=c, linewidth=0
    )
    ax.add_collection(collection)
    _add_outline_lines(
        ax,
        _outline_segments_xy(vertices, faces, outline_edges, view),
        linewidth=outline_linewidth,
    )
    return ax


def _content_mask(rgba, alpha_thr=8, white_thr=250):
    """Boolean mask of non-empty (non-transparent / non-white) pixels."""
    rgba = np.asarray(rgba)
    alpha = rgba[:, :, 3] if rgba.shape[2] == 4 else np.full(rgba.shape[:2], 255)
    rgb = rgba[:, :, :3]
    return (alpha > alpha_thr) & np.any(rgb < white_thr, axis=2)


def _crop_rgba(
    rgba,
    pad=4,
    alpha_thr=8,
    white_thr=250,
    *,
    top=True,
    bottom=True,
    left=True,
    right=True,
):
    """Tight-crop an RGBA image; sides can be enabled independently."""
    rgba = np.asarray(rgba)
    if rgba.ndim != 3 or rgba.shape[2] < 3:
        return rgba
    content = _content_mask(rgba, alpha_thr=alpha_thr, white_thr=white_thr)
    if not np.any(content):
        return rgba
    rows = np.any(content, axis=1)
    cols = np.any(content, axis=0)
    r0, r1 = np.flatnonzero(rows)[[0, -1]]
    c0, c1 = np.flatnonzero(cols)[[0, -1]]
    if top:
        r0 = max(0, r0 - pad)
    else:
        r0 = 0
    if bottom:
        r1 = min(rgba.shape[0] - 1, r1 + pad)
    else:
        r1 = rgba.shape[0] - 1
    if left:
        c0 = max(0, c0 - pad)
    else:
        c0 = 0
    if right:
        c1 = min(rgba.shape[1] - 1, c1 + pad)
    else:
        c1 = rgba.shape[1] - 1
    return rgba[r0 : r1 + 1, c0 : c1 + 1]


def _render_mesh_panel_rgba(
    vertices,
    faces,
    face_colors,
    view,
    brain_alpha=1,
    dpi=300,
    panel_size=4.0,
    outline_edges=None,
    outline_linewidth=0.55,
    parcel_labels=None,
):
    """Render one mesh view to a tightly cropped opaque RGB/A uint8 array.

    Uses the same non-antialiased PolyCollection as the single-hemi path so
    overlapping faces do not leave translucent AA fringe. Cluster outlines are
    drawn over optional cyan parcellation boundaries. Positive vertex labels
    identify numbered parcels; zero is reserved for unlabeled regions.
    """
    fig = plt.figure(figsize=(panel_size, panel_size), dpi=dpi, facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1], frameon=False, aspect=1, xticks=[], yticks=[])
    ax.set_xlim(-1, 1)
    ax.set_ylim(-0.55, 0.55)
    ax.set_facecolor("white")
    t, c, order = _project_mesh(vertices, faces, face_colors, view, brain_alpha)
    c = np.asarray(c, dtype=np.float64).copy()
    c[:, 3] = 1.0
    collection = PolyCollection(
        t,
        closed=True,
        antialiased=False,
        facecolor=c,
        edgecolor=c,
        linewidth=0,
    )
    ax.add_collection(collection)
    if parcel_labels is not None:
        _add_outline_lines(
            ax,
            _parcel_segments_xy(vertices, faces, parcel_labels, view),
            color="#00c8f0",
            linewidth=0.28,
        )
        _draw_parcel_numbers(ax, collection, np.asarray(parcel_labels)[faces[order]], c)
    _add_outline_lines(
        ax,
        _outline_segments_xy(vertices, faces, outline_edges, view),
        linewidth=outline_linewidth,
    )
    fig.canvas.draw()
    rgba = np.asarray(fig.canvas.buffer_rgba()).copy()
    plt.close(fig)
    # Force opaque RGB (drop any canvas alpha quirks).
    out = np.empty_like(rgba)
    out[:, :, :3] = rgba[:, :, :3]
    out[:, :, 3] = 255
    return _crop_rgba(out)


def _compose_panel_grid(
    panels, gap_x=50, gap_y=50, bg=(255, 255, 255, 255), outer_pad=2
):
    """Compose a 2×2 opaque RGBA grid; trim white from outer top/bottom only."""
    assert len(panels) == 2 and all(len(row) == 2 for row in panels)
    row_h = [max(panels[r][0].shape[0], panels[r][1].shape[0]) for r in range(2)]
    col_w = [max(panels[0][c].shape[1], panels[1][c].shape[1]) for c in range(2)]

    def _pad_to(img, h, w, valign="center"):
        out = np.full((h, w, 4), bg, dtype=np.uint8)
        if valign == "top":
            y0 = 0
        elif valign == "bottom":
            y0 = h - img.shape[0]
        else:
            y0 = (h - img.shape[0]) // 2
        x0 = (w - img.shape[1]) // 2
        # Opaque paste (panels are fully opaque RGB on white).
        src = img
        if src.shape[2] == 4:
            out[y0 : y0 + src.shape[0], x0 : x0 + src.shape[1]] = src
            out[y0 : y0 + src.shape[0], x0 : x0 + src.shape[1], 3] = 255
        else:
            out[y0 : y0 + src.shape[0], x0 : x0 + src.shape[1], :3] = src
            out[y0 : y0 + src.shape[0], x0 : x0 + src.shape[1], 3] = 255
        return out

    # Top row: bottom-align so leftover height is above brains (then cropped off).
    # Bottom row: top-align so leftover height is below brains (then cropped off).
    top_cells = [
        _pad_to(panels[0][c], row_h[0], col_w[c], valign="bottom") for c in range(2)
    ]
    bot_cells = [
        _pad_to(panels[1][c], row_h[1], col_w[c], valign="top") for c in range(2)
    ]
    vgap0 = np.full((row_h[0], gap_x, 4), bg, dtype=np.uint8)
    vgap1 = np.full((row_h[1], gap_x, 4), bg, dtype=np.uint8)
    top = np.concatenate([top_cells[0], vgap0, top_cells[1]], axis=1)
    bot = np.concatenate([bot_cells[0], vgap1, bot_cells[1]], axis=1)
    # Drop white above the lateral brains and below the medial brains.
    top = _crop_rgba(top, pad=outer_pad, top=True, bottom=False, left=False, right=False)
    bot = _crop_rgba(bot, pad=outer_pad, top=False, bottom=True, left=False, right=False)
    hgap = np.full((gap_y, top.shape[1], 4), bg, dtype=np.uint8)
    # Rows may differ in width after independent crops; pad the narrower to match.
    if top.shape[1] != bot.shape[1]:
        w = max(top.shape[1], bot.shape[1])

        def _pad_w(img, w):
            if img.shape[1] == w:
                return img
            out = np.full((img.shape[0], w, 4), bg, dtype=np.uint8)
            x0 = (w - img.shape[1]) // 2
            out[:, x0 : x0 + img.shape[1]] = img
            return out

        top = _pad_w(top, w)
        bot = _pad_w(bot, w)
        hgap = np.full((gap_y, w, 4), bg, dtype=np.uint8)
    stacked = np.concatenate([top, hgap, bot], axis=0)
    stacked[:, :, 3] = 255
    return stacked


def _compose_panel_row(panels, gap_x=50, bg=(255, 255, 255, 255), outer_pad=2):
    """Compose a 1×N opaque RGBA row; trim white from top and bottom."""
    assert len(panels) >= 1
    row_h = max(p.shape[0] for p in panels)
    col_w = [p.shape[1] for p in panels]

    def _pad_to(img, h, w):
        out = np.full((h, w, 4), bg, dtype=np.uint8)
        y0 = (h - img.shape[0]) // 2
        x0 = (w - img.shape[1]) // 2
        src = img
        if src.shape[2] == 4:
            out[y0 : y0 + src.shape[0], x0 : x0 + src.shape[1]] = src
        else:
            out[y0 : y0 + src.shape[0], x0 : x0 + src.shape[1], :3] = src
        out[y0 : y0 + src.shape[0], x0 : x0 + src.shape[1], 3] = 255
        return out

    cells = [_pad_to(panels[i], row_h, col_w[i]) for i in range(len(panels))]
    parts = [cells[0]]
    for i in range(1, len(cells)):
        parts.append(np.full((row_h, gap_x, 4), bg, dtype=np.uint8))
        parts.append(cells[i])
    row = np.concatenate(parts, axis=1)
    row = _crop_rgba(row, pad=outer_pad, top=True, bottom=True, left=False, right=False)
    row[:, :, 3] = 255
    return row


def _compose_2x2_corner_empty(
    top_left,
    top_right,
    bottom_right,
    gap_x=50,
    gap_y=50,
    bg=(255, 255, 255, 255),
    outer_pad=2,
    label_h=0,
):
    """2×2 grid with blank bottom-left cell (for an overlaid colorbar).

    Returns ``(rgba, layout)`` where ``layout`` has image-pixel rects
    ``(x0, y0, w, h)`` (origin at top-left): ``bl``, ``a``, ``b``.
    ``label_h`` adds a white band above the top row (label a) and above
    the bottom row (label b, right column).
    """
    col0_w = max(int(top_left.shape[1]), 1)
    col1_w = max(int(top_right.shape[1]), int(bottom_right.shape[1]))
    row0_h = max(int(top_left.shape[0]), int(top_right.shape[0]))
    row1_h = int(bottom_right.shape[0])
    bottom_left = np.full((row1_h, col0_w, 4), bg, dtype=np.uint8)

    def _pad_to(img, h, w, valign="center"):
        out = np.full((h, w, 4), bg, dtype=np.uint8)
        if valign == "top":
            y0 = 0
        elif valign == "bottom":
            y0 = h - img.shape[0]
        else:
            y0 = (h - img.shape[0]) // 2
        x0 = (w - img.shape[1]) // 2
        src = img
        if src.shape[2] == 4:
            out[y0 : y0 + src.shape[0], x0 : x0 + src.shape[1]] = src
        else:
            out[y0 : y0 + src.shape[0], x0 : x0 + src.shape[1], :3] = src
        out[y0 : y0 + src.shape[0], x0 : x0 + src.shape[1], 3] = 255
        return out

    def _pad_w(img, width):
        if img.shape[1] == width:
            return img, 0
        out = np.full((img.shape[0], width, 4), bg, dtype=np.uint8)
        x0 = (width - img.shape[1]) // 2
        out[:, x0 : x0 + img.shape[1]] = img
        return out, x0

    tl = _pad_to(top_left, row0_h, col0_w, valign="bottom")
    tr = _pad_to(top_right, row0_h, col1_w, valign="bottom")
    bl = _pad_to(bottom_left, row1_h, col0_w, valign="top")
    br = _pad_to(bottom_right, row1_h, col1_w, valign="top")
    top = np.concatenate(
        [tl, np.full((row0_h, gap_x, 4), bg, dtype=np.uint8), tr], axis=1
    )
    bot = np.concatenate(
        [bl, np.full((row1_h, gap_x, 4), bg, dtype=np.uint8), br], axis=1
    )
    top = _crop_rgba(top, pad=outer_pad, top=True, bottom=False, left=False, right=False)
    bot = _crop_rgba(bot, pad=outer_pad, top=False, bottom=True, left=False, right=False)
    if top.shape[1] != bot.shape[1]:
        w = max(top.shape[1], bot.shape[1])
        top, _ = _pad_w(top, w)
        bot, bot_x0 = _pad_w(bot, w)
    else:
        bot_x0 = 0
        w = top.shape[1]
    hgap = np.full((gap_y, w, 4), bg, dtype=np.uint8)
    parts = []
    y = 0
    label_h = max(0, int(label_h))
    if label_h:
        parts.append(np.full((label_h, w, 4), bg, dtype=np.uint8))
        a_rect = (bot_x0, y, w - bot_x0, label_h)
        y += label_h
    else:
        a_rect = (bot_x0, 0, w - bot_x0, 0)
    parts.append(top)
    y_after_top = y + top.shape[0]
    parts.append(hgap)
    y_after_gap = y_after_top + gap_y
    if label_h:
        parts.append(np.full((label_h, w, 4), bg, dtype=np.uint8))
        b_x0 = bot_x0 + col0_w + gap_x
        b_rect = (b_x0, y_after_gap, max(1, w - b_x0), label_h)
        y_bot = y_after_gap + label_h
    else:
        b_rect = (bot_x0 + col0_w + gap_x, y_after_gap, col1_w, 0)
        y_bot = y_after_gap
    parts.append(bot)
    stacked = np.concatenate(parts, axis=0)
    stacked[:, :, 3] = 255
    bl_rect = (bot_x0, y_bot, col0_w, bot.shape[0])
    return stacked, {"bl": bl_rect, "a": a_rect, "b": b_rect}


def _savefig_rgb_grid(
    grid_rgb,
    save_file,
    *,
    dpi=300,
    colorbar=False,
    colorbar_specs=None,
    colorbar_title_position="top",
    cb_frac=0.10,
    edge_pad=100,
    colorbar_pixel_rect=None,
    panel_labels=None,
):
    """Save an opaque RGB panel grid at 1:1 pixels.

    Colorbar placement:
      - default: vertical strip on the right (``cb_frac`` of figure width)
      - ``colorbar_pixel_rect=(x0, y0, w, h)``: place inside that image rectangle
        (origin at top-left of ``grid_rgb``); no side strip is added.

    ``panel_labels`` is a list of dicts with ``letter``, ``title``, and
    ``rect=(x0, y0, w, h)`` in image pixels (origin at top-left of the grid).

    ``edge_pad`` is white margin in pixels around the whole figure (not per panel).
    """
    # Keep labels/ticks as Helvetica text in PDF/SVG (not paths, not bold).
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = ["Helvetica", "Arial", "DejaVu Sans"]
    plt.rcParams["font.weight"] = "normal"
    plt.rcParams["pdf.fonttype"] = 42
    plt.rcParams["ps.fonttype"] = 42
    plt.rcParams["pdf.use14corefonts"] = True
    plt.rcParams["svg.fonttype"] = "none"

    grid_rgb = np.ascontiguousarray(grid_rgb[:, :, :3])
    gh, gw = grid_rgb.shape[:2]
    use_cb = bool(colorbar and colorbar_specs)
    corner_cb = colorbar_pixel_rect is not None and use_cb
    frac = 0.0 if corner_cb else (cb_frac if use_cb else 0.0)
    fig_dpi = float(dpi)
    pad = max(0, int(edge_pad))
    inner_w = gw / max(1e-6, 1.0 - frac)
    inner_h = float(gh)
    total_w = inner_w + 2 * pad
    total_h = inner_h + 2 * pad
    fig = plt.figure(
        figsize=(total_w / fig_dpi, total_h / fig_dpi),
        dpi=fig_dpi,
        facecolor="white",
    )
    brain_left = pad / total_w
    brain_bottom = pad / total_h
    brain_width = gw / total_w
    brain_height = gh / total_h
    ax = fig.add_axes([brain_left, brain_bottom, brain_width, brain_height])
    ax.imshow(grid_rgb, interpolation="nearest", origin="upper")
    ax.set_axis_off()
    ax.set_aspect("equal")
    ax.set_xlim(-0.5, gw - 0.5)
    ax.set_ylim(gh - 0.5, -0.5)

    if use_cb:
        if corner_cb:
            x0, y0, rw, rh = [float(v) for v in colorbar_pixel_rect]
            # Inset a vertical colorbar within the blank cell.
            cell_left = brain_left + (x0 / gw) * brain_width
            cell_bottom = brain_bottom + ((gh - (y0 + rh)) / gh) * brain_height
            cell_width = (rw / gw) * brain_width
            cell_height = (rh / gh) * brain_height
            cb_w = max(1e-3, 0.12 * cell_width)
            cax_rects = [
                [
                    cell_left + 0.44 * cell_width,
                    cell_bottom + 0.18 * cell_height,
                    cb_w,
                    0.64 * cell_height,
                ]
            ]
        else:
            n_cb = len(colorbar_specs)
            strip_left = brain_left + brain_width
            strip_width = (inner_w - gw) / total_w
            cb_left = strip_left + 0.20 * strip_width
            cb_width = max(1e-3, 0.40 * strip_width)
            y0 = brain_bottom
            yspan = brain_height

            def _vrect(y_lo_frac, y_hi_frac):
                return [
                    cb_left,
                    y0 + y_lo_frac * yspan,
                    cb_width,
                    (y_hi_frac - y_lo_frac) * yspan,
                ]

            if n_cb == 1:
                cax_rects = [_vrect(0.20, 0.80)]
            elif n_cb == 2:
                cax_rects = [_vrect(0.52, 0.87), _vrect(0.10, 0.45)]
            else:
                cax_rects = [
                    _vrect(
                        0.08 + i * (0.84 / n_cb),
                        0.08 + (i + 1) * (0.84 / n_cb) - 0.02,
                    )
                    for i in range(n_cb)
                ]
        for spec, cax_rect in zip(colorbar_specs, cax_rects):
            _add_plot_colorbar(
                fig,
                cmap=spec["cmap"],
                vmin=spec["vmin"],
                vmax=spec["vmax"],
                face_colors=spec.get("face_colors"),
                discrete_colorbar=spec.get("discrete_colorbar", False),
                discrete_bounds=spec.get("discrete_bounds"),
                discrete_ticks=spec.get("discrete_ticks"),
                colorbar_title=spec.get("title", ""),
                colorbar_title_position=colorbar_title_position,
                cax_rect=cax_rect,
            )

    if panel_labels:
        _draw_panel_labels(
            fig,
            panel_labels,
            gw=gw,
            gh=gh,
            brain_left=brain_left,
            brain_bottom=brain_bottom,
            brain_width=brain_width,
            brain_height=brain_height,
            total_w=total_w,
        )

    if save_file is not None:
        plt.savefig(save_file, dpi=fig_dpi, facecolor="white")
        filename, _ = os.path.splitext(save_file)
        kw = dict(dpi=fig_dpi, facecolor="white", transparent=False)
        plt.savefig(filename + ".svg", **kw)
        plt.savefig(filename + ".pdf", **kw)
    return fig


def _helvetica(size=14):
    return FontProperties(family="Helvetica", weight="normal", size=size)


def _draw_panel_labels(
    fig,
    labels,
    *,
    gw,
    gh,
    brain_left,
    brain_bottom,
    brain_width,
    brain_height,
    total_w,
):
    """Draw 'a  Title' labels as one Helvetica text object (not bold, not paths)."""
    fp = _helvetica(size=16)
    _ = total_w
    for lab in labels:
        x0, y0, rw, rh = [float(v) for v in lab["rect"]]
        if rh <= 0 or rw <= 0:
            continue
        left = brain_left + ((x0 + 8.0) / gw) * brain_width
        bottom = brain_bottom + ((gh - (y0 + rh)) / gh) * brain_height
        height = (rh / gh) * brain_height
        letter = str(lab.get("letter", "")).strip()
        title = str(lab.get("title", "")).strip()
        text = f"{letter}  {title}".strip()
        fig.text(
            left,
            bottom + 0.55 * height,
            text,
            fontproperties=fp,
            ha="left",
            va="center",
            color="black",
        )


def _add_plot_colorbar(
    fig,
    *,
    cmap,
    vmin,
    vmax,
    face_colors,
    discrete_colorbar,
    discrete_bounds,
    discrete_ticks,
    colorbar_title,
    colorbar_title_position,
    cax_rect=None,
):
    our_cmap = cmap if isinstance(cmap, colors.Colormap) else plt.get_cmap(cmap)
    if cax_rect is None:
        cax_rect = [0.92, 0.35, 0.02, 0.3]
    cax = fig.add_axes(cax_rect)
    if discrete_colorbar and discrete_bounds is not None:
        norm = BoundaryNorm(discrete_bounds, our_cmap.N)
        ticks = discrete_ticks if discrete_ticks is not None else [1, 2, 3]
        proxy_mappable = ScalarMappable(cmap=our_cmap, norm=norm)
        proxy_mappable.set_array([])
        cb = fig.colorbar(
            proxy_mappable,
            cax=cax,
            ticks=ticks,
            drawedges=False,
            orientation="vertical",
        )
        cb.ax.tick_params(size=0, labelsize=8)
        cb.ax.set_yticklabels([str(int(t)) for t in ticks], fontproperties=_helvetica(8))
    else:
        norm = Normalize(vmin=vmin, vmax=vmax)
        bounds = np.linspace(vmin, vmax, max(our_cmap.N, 2))
        ticks = [vmin, vmax]
        proxy_mappable = ScalarMappable(cmap=our_cmap, norm=norm)
        proxy_mappable.set_array(face_colors)
        cb = fig.colorbar(
            proxy_mappable,
            cax=cax,
            boundaries=bounds,
            ticks=ticks,
            drawedges=False,
            orientation="vertical",
        )
        cb.ax.tick_params(size=0, labelsize=8)
        cb.ax.set_yticklabels([f"{t:.2f}" for t in ticks], fontproperties=_helvetica(8))
    title_fp = _helvetica(10)
    if colorbar_title_position == "top":
        cb.ax.set_title(colorbar_title, fontproperties=title_fp)
    elif colorbar_title_position == "right":
        cb.ax.set_ylabel(colorbar_title, fontproperties=title_fp, rotation=270)
    elif colorbar_title_position == "left":
        cb.ax.set_ylabel(colorbar_title, fontproperties=title_fp)
        cb.ax.yaxis.set_label_position("left")
    return cb


def plot_brain(
    subject="fsaverage",
    subjects_dir=None,
    surface="inflated",
    hemi="lh",
    sulc_map="curv",
    parc=None,
    roi_map=None,
    roi_map_edge_color=None,
    roi_map_transparency=1.0,
    views=None,
    cmap="Reds",
    colorbar=True,
    colorbar_title="",
    colorbar_title_position="top",
    cmap_start=0.1,
    cmap_end=1.0,
    vmin=None,
    vmax=None,
    overlay_method="overlay",
    overlays=None,
    overlay_cmaps=None,
    overlay_threshold=None,
    overlay_interpolation="linear",
    overlay_agg="mean",
    outline_overlay=False,
    colorbar_titles=None,
    electrode_activations=None,
    vertex_distance=10.0,
    vertex_scaling="linear",
    scanner2tkr=(0, 0, 0),
    brain_cmap="Greys",
    brain_color_scale=(0.42, 0.58),
    brain_alpha=1,
    figsize=(8, 6),
    save_file=None,
    dpi=300,
    return_mesh=False,
):
    """Plot an inflated (or other) FreeSurfer surface with optional volume overlay.

    hemi
        ``lh``, ``rh``, or ``both`` (2×2: columns lh|rh, rows lateral|medial).
    overlays
        Sequence of NIfTI paths (volume → pial → inflated). One overlay uses
        ``cmap`` / ``colorbar_title``. Multiple overlays use ``overlay_cmaps``
        and ``colorbar_titles`` (one colorbar each); overlap faces are blended.
    overlay_threshold
        Keep faces with abs(value) greater than this (e.g. 0 to drop zeros).
    overlay_agg
        How vertex values become face values: ``mean`` (mean of nonzero
        vertices), ``max``, or ``categorical`` (single overlay only; labels 1/2/3).
    return_mesh
        If True, skip drawing and return mesh dict (used for hemi='both').
    """
    if hemi == "both":
        if return_mesh:
            raise ValueError("return_mesh is not supported with hemi='both'")
        common = dict(
            subject=subject,
            subjects_dir=subjects_dir,
            surface=surface,
            sulc_map=sulc_map,
            parc=parc,
            roi_map=roi_map,
            roi_map_edge_color=roi_map_edge_color,
            roi_map_transparency=roi_map_transparency,
            cmap=cmap,
            colorbar=False,
            colorbar_title=colorbar_title,
            colorbar_title_position=colorbar_title_position,
            colorbar_titles=colorbar_titles,
            cmap_start=cmap_start,
            cmap_end=cmap_end,
            vmin=vmin,
            vmax=vmax,
            overlay_method=overlay_method,
            overlays=overlays,
            overlay_cmaps=overlay_cmaps,
            overlay_threshold=overlay_threshold,
            overlay_interpolation=overlay_interpolation,
            overlay_agg=overlay_agg,
            outline_overlay=outline_overlay,
            electrode_activations=electrode_activations,
            vertex_distance=vertex_distance,
            vertex_scaling=vertex_scaling,
            scanner2tkr=scanner2tkr,
            brain_cmap=brain_cmap,
            brain_color_scale=brain_color_scale,
            brain_alpha=brain_alpha,
            return_mesh=True,
        )
        mesh_lh = plot_brain(hemi="lh", **common)
        mesh_rh = plot_brain(hemi="rh", **common)
        meshes = {"lh": mesh_lh, "rh": mesh_rh}
        # Render each view alone, crop whitespace, then pack (no overlapping axes).
        panel_order = (
            ("lh", "lateral"),
            ("rh", "lateral"),
            ("lh", "medial"),
            ("rh", "medial"),
        )
        # Render panels at the output dpi so the composed grid can be shown 1:1
        # (imshow resampling was washing colors into a translucent look).
        panel_dpi = max(int(dpi), 300)
        cropped = []
        for h, vname in panel_order:
            m = meshes[h]
            cropped.append(
                _render_mesh_panel_rgba(
                    m["vertices"],
                    m["faces"],
                    m["face_colors"],
                    VIEW_STRINGS[h][vname],
                    brain_alpha=brain_alpha,
                    dpi=panel_dpi,
                    outline_edges=m.get("outline_edges"),
                )
            )
        grid = _compose_panel_grid(
            [[cropped[0], cropped[1]], [cropped[2], cropped[3]]],
            gap_x=50,
            gap_y=50,
        )
        specs = None
        if colorbar:
            specs = mesh_lh.get("colorbar_specs") or []
            if not specs and mesh_lh["vmin"] is not None and mesh_lh["vmax"] is not None:
                specs = [
                    {
                        "cmap": mesh_lh["cmap"],
                        "vmin": mesh_lh["vmin"],
                        "vmax": mesh_lh["vmax"],
                        "face_colors": mesh_lh["face_colors"],
                        "discrete_colorbar": mesh_lh["discrete_colorbar"],
                        "discrete_bounds": mesh_lh["discrete_bounds"],
                        "discrete_ticks": mesh_lh["discrete_ticks"],
                        "title": colorbar_title,
                    }
                ]
        return _savefig_rgb_grid(
            grid,
            save_file,
            dpi=panel_dpi,
            colorbar=bool(colorbar and specs),
            colorbar_specs=specs,
            colorbar_title_position=colorbar_title_position,
            cb_frac=0.14 if colorbar else 0.0,
            edge_pad=100,
        )

    if views is None:
        views = ["lateral", "medial"]
    assert type(figsize) is tuple and len(figsize) == 2, "figsize must be tuple of length 2"
    if roi_map is not None:
        assert parc is not None, "Parcellation file is required to map rois"
    if subjects_dir is None:
        subjects_dir = get_subjects_dir(raise_error=True)

    if not os.path.exists(surface):
        surface = os.path.join(subjects_dir, subject, "surf", hemi + os.path.extsep + surface)
    vertices, faces = read_surface(surface)
    if scanner2tkr is None:
        mri_orig = os.path.join(subjects_dir, subject, "mri", "orig.mgz")
        scanner2tkr, _ = run_subprocess(["mri_info", "--scanner2tkr", mri_orig])
        scanner2tkr = np.fromstring(scanner2tkr, sep=" ").astype(float)
        scanner2tkr = scanner2tkr.reshape(4, 4)
        scanner2tkr = scanner2tkr[0:3, -1]
    vertices -= scanner2tkr

    if parc is not None:
        if not os.path.exists(parc):
            parc = os.path.join(
                subjects_dir, subject, "label", hemi + os.path.extsep + parc + ".annot"
            )
        assert os.path.exists(parc), "could not locate parcellation file at %s" % parc
        annot_vert, annot_tbl, annot_anatomy = _read_annot(parc)

    parsed_views = []
    for vv in views:
        if type(vv) == str:
            parsed_views.append(VIEW_STRINGS[hemi][vv])
        else:
            parsed_views.append(vv + (0,))
    views = parsed_views

    vertex_activations = []
    if electrode_activations is not None:
        if os.path.splitext(surface)[1] == ".pial":
            vertices_pial = vertices
        else:
            pial_path = os.path.join(
                subjects_dir, subject, "surf", hemi + os.path.extsep + "pial"
            )
            vertices_pial, _ = read_surface(pial_path)
            vertices_pial -= scanner2tkr
        for i in range(electrode_activations.shape[0]):
            coords = electrode_activations[i, 0:3]
            val = electrode_activations[i, 3]
            tmp = np.sqrt(
                (vertices_pial[:, 0] - coords[0]) ** 2
                + (vertices_pial[:, 1] - coords[1]) ** 2
                + (vertices_pial[:, 2] - coords[2]) ** 2
            )
            vertex_id = np.argmin(tmp)
            tmp = np.sqrt(
                (vertices_pial[:, 0] - vertices_pial[vertex_id, 0]) ** 2
                + (vertices_pial[:, 1] - vertices_pial[vertex_id, 1]) ** 2
                + (vertices_pial[:, 2] - vertices_pial[vertex_id, 2]) ** 2
            )
            vertex_nbrs = np.where(tmp < vertex_distance)[0]
            vertex_nbrs = vertex_nbrs[np.argsort(tmp[vertex_nbrs])]
            if vertex_scaling == "gaussian":
                mx = np.max(tmp[vertex_nbrs])
                sigma = 0.8 / 2
                vertex_vals = np.exp(-(((tmp[vertex_nbrs] / mx) ** 2) / (2 * sigma**2)))
            else:
                vertex_vals = val * (1 - tmp[vertex_nbrs] / vertex_distance)
            vertex_activations.append([vertex_nbrs, vertex_vals])

    vert_range = max(vertices.max(0) - vertices.min(0))
    vertices = (vertices - (vertices.max(0) + vertices.min(0)) / 2) / vert_range

    sulc = np.ones(vertices.shape[0]) * 0.5
    if sulc_map is not None:
        if os.path.exists(sulc_map):
            sulc_file = sulc_map
        else:
            sulc_file = os.path.join(
                subjects_dir, subject, "surf", hemi + os.path.extsep + sulc_map
            )
        assert os.path.exists(sulc_file), "could not locate sulc_map file at %s" % sulc_file
        sulc = read_curvature(sulc_file, binary=False)
    sulc_faces = np.mean(sulc[faces], axis=1)
    if sulc_faces.min() != sulc_faces.max():
        sulc_faces[np.where(sulc_faces <= 0)] = 0
        sulc_faces[np.where(sulc_faces > 0)] = 1

    greys = plt.get_cmap(brain_cmap, 512)
    greys_narrow = ListedColormap(
        greys(np.linspace(brain_color_scale[0], brain_color_scale[1], 256))
    )
    face_colors = greys_narrow(sulc_faces)

    discrete_colorbar = False
    discrete_bounds = None
    discrete_ticks = None
    colorbar_specs = []
    outline_edges = np.zeros((0, 2), dtype=int)
    if overlays is not None:
        if os.path.splitext(surface)[1] == ".pial":
            surf = surface
        else:
            surf = os.path.join(
                subjects_dir, subject, "surf", hemi + os.path.extsep + "pial"
            )

        n_ov = len(overlays)
        cmaps_use = list(overlay_cmaps) if overlay_cmaps is not None else [cmap] * n_ov
        if len(cmaps_use) < n_ov:
            cmaps_use = cmaps_use + [cmaps_use[-1]] * (n_ov - len(cmaps_use))
        titles_use = (
            list(colorbar_titles)
            if colorbar_titles is not None
            else ([colorbar_title] * n_ov if n_ov > 1 else [colorbar_title])
        )
        if len(titles_use) < n_ov:
            titles_use = titles_use + [""] * (n_ov - len(titles_use))

        # Multi-overlay continuous: blend RGBA on overlapping faces.
        use_multi = n_ov > 1 and overlay_agg != "categorical"
        if use_multi:
            accum = np.zeros((faces.shape[0], 4), dtype=np.float64)
            weights = np.zeros(faces.shape[0], dtype=np.float64)
            for i, ov_path in enumerate(overlays):
                img = load_img(ov_path)
                overlay = vol_to_surf(img, surf, interpolation=overlay_interpolation)
                face_verts = np.nan_to_num(overlay[faces], nan=0.0)
                overlay_faces = _face_agg(face_verts, how=overlay_agg)
                ov_vmin = vmin
                ov_vmax = vmax
                if ov_vmin is None:
                    ov_vmin = float(np.nanmin(overlay_faces))
                if ov_vmax is None:
                    ov_vmax = float(np.nanmax(overlay_faces))
                thr = overlay_threshold if overlay_threshold is not None else -np.inf
                kept = np.abs(overlay_faces) > thr
                cmap_obj = _as_cmap(cmaps_use[i], cmap_start, cmap_end)
                denom = ov_vmax - ov_vmin if ov_vmax != ov_vmin else 1.0
                scaled = np.clip((overlay_faces - ov_vmin) / denom, 0.0, 1.0)
                rgba = cmap_obj(scaled)
                accum[kept] += rgba[kept]
                weights[kept] += 1.0
                colorbar_specs.append(
                    {
                        "cmap": cmap_obj,
                        "vmin": ov_vmin,
                        "vmax": ov_vmax,
                        "face_colors": rgba,
                        "discrete_colorbar": False,
                        "discrete_bounds": None,
                        "discrete_ticks": None,
                        "title": titles_use[i],
                    }
                )
            painted = weights > 0
            face_colors[painted] = accum[painted] / weights[painted, None]
            if colorbar_specs:
                vmin = colorbar_specs[0]["vmin"]
                vmax = colorbar_specs[0]["vmax"]
                cmap = colorbar_specs[0]["cmap"]
            if outline_overlay and np.any(painted):
                outline_edges = _overlay_boundary_edges(faces, np.flatnonzero(painted))
        else:
            kept_indices = np.arange(sulc_faces.shape[0])
            img = load_img(overlays[0])
            overlay = vol_to_surf(img, surf, interpolation=overlay_interpolation)
            face_verts = np.nan_to_num(overlay[faces], nan=0.0)

            if overlay_agg == "categorical":
                rounded = np.rint(face_verts)
                has_a = np.any((rounded == 1) | (rounded == 3), axis=1)
                has_b = np.any((rounded == 2) | (rounded == 3), axis=1)
                overlay_faces = np.zeros(faces.shape[0], dtype=np.float64)
                overlay_faces[has_a & ~has_b] = 1.0
                overlay_faces[~has_a & has_b] = 2.0
                overlay_faces[has_a & has_b] = 3.0
            else:
                overlay_faces = _face_agg(face_verts, how=overlay_agg)

            if vmin is None:
                vmin = float(np.nanmin(overlay_faces))
            if vmax is None:
                vmax = float(np.nanmax(overlay_faces))

            if overlay_threshold is not None:
                valid_indices = np.where(np.abs(overlay_faces) > overlay_threshold)[0]
                kept_indices = [i for i in kept_indices if i in valid_indices]

            if overlay_agg == "categorical":
                if isinstance(cmap, list):
                    color_list = [to_rgba(c) for c in cmap]
                else:
                    base = plt.get_cmap(cmap)
                    color_list = [base(x) for x in (0.0, 0.5, 1.0)]
                while len(color_list) < 3:
                    color_list.append(color_list[-1])
                cmap_obj = ListedColormap(color_list[:3])
                for lab, rgba in (
                    (1, color_list[0]),
                    (2, color_list[1]),
                    (3, color_list[2]),
                ):
                    idx = np.intersect1d(
                        kept_indices, np.where(overlay_faces == lab)[0]
                    )
                    if idx.size:
                        face_colors[idx] = rgba
                discrete_colorbar = True
                discrete_bounds = [0.5, 1.5, 2.5, 3.5]
                discrete_ticks = [1, 2, 3]
                vmin, vmax = 1.0, 3.0
                cmap = cmap_obj
            else:
                cmap_obj = _as_cmap(cmap, cmap_start, cmap_end)
                denom = vmax - vmin if vmax != vmin else 1.0
                scaled = (overlay_faces - vmin) / denom
                face_colors[kept_indices] = cmap_obj(scaled[kept_indices])
                cmap = cmap_obj

            colorbar_specs.append(
                {
                    "cmap": cmap,
                    "vmin": vmin,
                    "vmax": vmax,
                    "face_colors": face_colors,
                    "discrete_colorbar": discrete_colorbar,
                    "discrete_bounds": discrete_bounds,
                    "discrete_ticks": discrete_ticks,
                    "title": titles_use[0] if titles_use else colorbar_title,
                }
            )

            if outline_overlay:
                kept_arr = np.asarray(kept_indices, dtype=int)
                if overlay_agg == "categorical":
                    kept_arr = kept_arr[overlay_faces[kept_arr] > 0]
                outline_edges = _overlay_boundary_edges(faces, kept_arr)

    label_masks = []
    label_val = []
    label_outlines = []
    if roi_map is not None:
        vals = list(roi_map.values())
        if vmin is None:
            vmin = np.min(vals)
        if vmax is None:
            vmax = np.max(vals)
        norm = colors.Normalize(vmin=vmin, vmax=vmax)
        cmap_obj = _as_cmap(cmap, cmap_start, cmap_end)
        cmap = cmap_obj
        for roi in roi_map:
            l_mask = np.zeros(vertices.shape[0]).astype(bool)
            idx_ = annot_anatomy.index(roi.encode())
            vertex_val = annot_tbl[idx_, -1]
            vertex_idx = np.where(annot_vert == vertex_val)[0]
            l_mask[vertex_idx] = 1
            label_masks.append(l_mask)
            label_val.append(roi_map[roi])
            if roi_map_edge_color is not None:
                l_outline = np.zeros(vertices.shape[0]).astype(bool)
                scalars = np.zeros(vertices.shape[0])
                scalars[vertex_idx] = 1
                keep_idx = _label_border_vertices(faces, scalars)
                keep_idx = np.in1d(faces.ravel(), keep_idx)
                keep_idx.shape = faces.shape
                keep_idx = faces[np.any(keep_idx, axis=1)]
                l_outline[np.unique(keep_idx)] = 1
                label_outlines.append(l_outline)
        label_mask_faces = [np.median(lab[faces], axis=1) for lab in label_masks]
        for i, lab in enumerate(label_mask_faces):
            l_idx = np.where(lab >= 0.5)
            if overlay_method == "blend":
                face_colors[l_idx] = (
                    face_colors[l_idx]
                    * cmap_obj(norm(label_val[i]))
                    * np.array((1, 1, 1, roi_map_transparency))
                )
            else:
                face_colors[l_idx] = cmap_obj(norm(label_val[i])) * np.array(
                    (1, 1, 1, roi_map_transparency)
                )
        if roi_map_edge_color is not None:
            if isinstance(roi_map_edge_color, str) and (roi_map_edge_color == "thin"):
                from nilearn.plotting.surf_plotting import _get_faces_on_edge

                texture = np.zeros(vertices.shape[0]).astype(bool)
                texture[faces[:, 0]] = face_colors[:, 0] != face_colors[:, 1]
                for level in np.unique(texture):
                    roi_indices = np.where(texture == level)[0]
                    faces_outside = _get_faces_on_edge(faces, roi_indices)
                    face_colors[faces_outside] = [0.0, 0.0, 0.0, 1.0]
            else:
                label_outline_faces = [
                    np.median(lab[faces], axis=1) for lab in label_outlines
                ]
                for lab in label_outline_faces:
                    l_idx = np.where(lab >= 0.5)
                    face_colors[l_idx] = roi_map_edge_color + list([1])

    if vertex_activations:
        if vmin is None:
            vmin = float(electrode_activations[:, 3].min())
        if vmax is None:
            vmax = float(electrode_activations[:, 3].max())
        norm = colors.Normalize(vmin=vmin, vmax=vmax)
        cmap_obj = _as_cmap(cmap, 0.1, 1.0)
        cmap = cmap_obj
        indices = np.concatenate([nbrs for nbrs, _ in vertex_activations])
        vert_indices = {k: [] for k in indices}
        for vertex_nbrs, vertex_vals in vertex_activations:
            for i, idx in enumerate(vertex_nbrs):
                vert_indices[idx].append(vertex_vals[i])
        for idx in vert_indices:
            idx_ = np.where(faces == idx)[0]
            if overlay_method == "blend":
                face_colors[idx_] = face_colors[idx_] * cmap_obj(
                    norm(np.max(vert_indices[idx]))
                )
            else:
                face_colors[idx_] = cmap_obj(norm(np.max(vert_indices[idx])))

    if return_mesh:
        return {
            "vertices": vertices,
            "faces": faces,
            "face_colors": face_colors,
            "outline_edges": outline_edges,
            "vmin": vmin,
            "vmax": vmax,
            "cmap": cmap,
            "discrete_colorbar": discrete_colorbar,
            "discrete_bounds": discrete_bounds,
            "discrete_ticks": discrete_ticks,
            "colorbar_specs": colorbar_specs,
        }

    fig = plt.figure(figsize=figsize)
    axwidth = 1 / len(views)
    for i, view in enumerate(views):
        _draw_mesh_view(
            fig,
            ((i) * axwidth, 0, axwidth, 1),
            vertices,
            faces,
            face_colors,
            view,
            brain_alpha,
            outline_edges=outline_edges,
        )
    plt.subplots_adjust(wspace=0)

    if colorbar and vmin is not None and vmax is not None:
        _add_plot_colorbar(
            fig,
            cmap=cmap,
            vmin=vmin,
            vmax=vmax,
            face_colors=face_colors,
            discrete_colorbar=discrete_colorbar,
            discrete_bounds=discrete_bounds,
            discrete_ticks=discrete_ticks,
            colorbar_title=colorbar_title,
            colorbar_title_position=colorbar_title_position,
            cax_rect=[0.48, 0.5, 0.04, 0.2],
        )

    if save_file is not None:
        plt.savefig(save_file, dpi=dpi)
        filename, _ = os.path.splitext(save_file)
        for axx in [ax for ax in fig.axes if ax.get_label() == "mesh"]:
            axx.collections[0].set_rasterized(True)
        plt.savefig(filename + ".svg", transparent=True, dpi=dpi)
    return fig
