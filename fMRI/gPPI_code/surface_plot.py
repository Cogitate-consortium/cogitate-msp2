"""Inflated-surface brain plots.

``plot_brain`` is adapted from the seeg2bids-pipeline 4-view renderer:
https://github.com/greydongilmore/seeg2bids-pipeline
"""

from __future__ import annotations

import os

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.collections import PolyCollection
from matplotlib.colors import BoundaryNorm, ListedColormap, Normalize, to_rgba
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
    base = plt.get_cmap(cmap)
    return ListedColormap(base(np.linspace(start, end, n)))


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


def _draw_mesh_view(fig, rect, vertices, faces, face_colors, view, brain_alpha=1):
    """Draw one shaded mesh view into fig at rect = [left, bottom, width, height]."""
    mvp = (
        perspective(25, 1, 1, 100)
        @ translate(0, 0, -3 - (view[2] > 0) * 1)
        @ xrotate(-90)
        @ zrotate(180)
        @ zrotate(view[0])
        @ yrotate(view[1])
        @ xrotate(view[2])
    )
    light = np.array([0, 0, 1, 1]) @ zrotate(view[0]) @ yrotate(view[1]) @ xrotate(
        view[2]
    )
    intensity = shading_intensity(vertices, faces, light=light[:3], shading=0.7)
    fcolor = face_colors.copy()
    fcolor[:, 0] *= intensity
    fcolor[:, 1] *= intensity
    fcolor[:, 2] *= intensity
    v = np.c_[vertices, np.ones(len(vertices))] @ mvp.T
    v /= v[:, 3].reshape(-1, 1)
    v = v[faces]
    t = v[:, :, :2]
    z = -v[:, :, 2].mean(axis=1)
    zorder = np.argsort(z)
    t, c = t[zorder, :], fcolor[zorder, :]
    ax = fig.add_axes(
        rect,
        xlim=[-1, +1],
        ylim=[-0.6, +0.6],
        frameon=False,
        aspect=1,
        xticks=[],
        yticks=[],
        label="mesh",
    )
    collection = PolyCollection(
        t, closed=True, antialiased=False, facecolor=c, edgecolor=c, linewidth=0
    )
    collection.set_alpha(brain_alpha)
    ax.add_collection(collection)
    return ax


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
        cb.ax.set_yticklabels([str(int(t)) for t in ticks])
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
        cb.ax.set_yticklabels([f"{t:.2f}" for t in ticks])
    if colorbar_title_position == "top":
        cb.ax.set_title(colorbar_title, fontsize=10)
    elif colorbar_title_position == "right":
        cb.ax.set_ylabel(colorbar_title, fontsize=10, rotation=270)
    elif colorbar_title_position == "left":
        cb.ax.set_ylabel(colorbar_title, fontsize=10)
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
    overlay_threshold=None,
    overlay_interpolation="linear",
    overlay_agg="mean",
    outline_overlay=False,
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
        Sequence of NIfTI paths; only the first is used (volume → pial → inflated).
    overlay_threshold
        Keep faces with abs(value) greater than this (e.g. 0 to drop zeros).
    overlay_agg
        How vertex values become face values: ``mean`` (continuous), ``max``,
        or ``categorical`` for integer labels 1/2/3 where 3 means both 1 and 2
        (recomputes face labels from vertex presence so clusters are not diluted).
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
            cmap_start=cmap_start,
            cmap_end=cmap_end,
            vmin=vmin,
            vmax=vmax,
            overlay_method=overlay_method,
            overlays=overlays,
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
        if figsize == (8, 6):
            figsize = (10, 10)
        fig = plt.figure(figsize=figsize)
        # columns: lh | rh ; rows: lateral (top) | medial (bottom)
        panels = (
            ("lh", "lateral", [0.02, 0.52, 0.44, 0.44]),
            ("rh", "lateral", [0.48, 0.52, 0.44, 0.44]),
            ("lh", "medial", [0.02, 0.04, 0.44, 0.44]),
            ("rh", "medial", [0.48, 0.04, 0.44, 0.44]),
        )
        meshes = {"lh": mesh_lh, "rh": mesh_rh}
        for h, vname, rect in panels:
            m = meshes[h]
            view = VIEW_STRINGS[h][vname]
            _draw_mesh_view(
                fig, rect, m["vertices"], m["faces"], m["face_colors"], view, brain_alpha
            )
        if colorbar and mesh_lh["vmin"] is not None and mesh_lh["vmax"] is not None:
            _add_plot_colorbar(
                fig,
                cmap=mesh_lh["cmap"],
                vmin=mesh_lh["vmin"],
                vmax=mesh_lh["vmax"],
                face_colors=mesh_lh["face_colors"],
                discrete_colorbar=mesh_lh["discrete_colorbar"],
                discrete_bounds=mesh_lh["discrete_bounds"],
                discrete_ticks=mesh_lh["discrete_ticks"],
                colorbar_title=colorbar_title,
                colorbar_title_position=colorbar_title_position,
                cax_rect=[0.93, 0.35, 0.02, 0.3],
            )
        if save_file is not None:
            plt.savefig(save_file, dpi=dpi)
            filename, _ = os.path.splitext(save_file)
            for axx in [ax for ax in fig.axes if ax.get_label() == "mesh"]:
                axx.collections[0].set_rasterized(True)
            plt.savefig(filename + ".svg", transparent=True, dpi=dpi)
        return fig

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
    if overlays is not None:
        kept_indices = np.arange(sulc_faces.shape[0])
        img = load_img(overlays[0])
        if os.path.splitext(surface)[1] == ".pial":
            surf = surface
        else:
            surf = os.path.join(
                subjects_dir, subject, "surf", hemi + os.path.extsep + "pial"
            )
        overlay = vol_to_surf(img, surf, interpolation=overlay_interpolation)
        face_verts = np.nan_to_num(overlay[faces], nan=0.0)

        if overlay_agg == "categorical":
            # Labels 1 / 2 / 3=both: recover presence per face (mean would dilute).
            rounded = np.rint(face_verts)
            has_a = np.any((rounded == 1) | (rounded == 3), axis=1)
            has_b = np.any((rounded == 2) | (rounded == 3), axis=1)
            overlay_faces = np.zeros(faces.shape[0], dtype=np.float64)
            overlay_faces[has_a & ~has_b] = 1.0
            overlay_faces[~has_a & has_b] = 2.0
            overlay_faces[has_a & has_b] = 3.0
        elif overlay_agg == "max":
            overlay_faces = np.max(face_verts, axis=1)
        else:
            overlay_faces = np.mean(face_verts, axis=1)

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
            for lab, rgba in ((1, color_list[0]), (2, color_list[1]), (3, color_list[2])):
                idx = np.intersect1d(kept_indices, np.where(overlay_faces == lab)[0])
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

        if outline_overlay:
            from nilearn.plotting.surf_plotting import _get_faces_on_edge
            from nilearn.regions import Parcellations

            ward = Parcellations(
                method="ward",
                n_parcels=50,
                standardize=False,
                smoothing_fwhm=None,
                memory="nilearn_cache",
                memory_level=1,
                verbose=0,
            )
            ward.fit(img)
            texture = vol_to_surf(ward.labels_img_, surf)
            texture[overlay == 0] = 0
            texture[overlay > overlay_threshold] = 1
            for level in np.unique(texture):
                roi_indices = np.where(texture == level)[0]
                faces_outside = _get_faces_on_edge(faces, roi_indices)
                face_colors[faces_outside] = [0.0, 0.0, 0.0, 1.0]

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
            "vmin": vmin,
            "vmax": vmax,
            "cmap": cmap,
            "discrete_colorbar": discrete_colorbar,
            "discrete_bounds": discrete_bounds,
            "discrete_ticks": discrete_ticks,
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
