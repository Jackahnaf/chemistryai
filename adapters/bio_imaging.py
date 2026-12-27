"""Cell and nucleus segmentation by classical image analysis (scikit-image).

This is a thresholding and watershed pipeline, not a learned segmentation model. It is
registered as a tool so that no one mistakes it for Cellpose or StarDist, whose learned
models are listed in the catalogue but are not executable in this deployment.
"""
from __future__ import annotations

import base64
import binascii
import hashlib
import io

from .base import Adapter, InputError
from .physics_fem import _enum, _num

EXAMPLES = ("synthetic_nuclei", "human_mitosis", "cells3d_nuclei", "coins")
MAX_PIXELS = 4_000_000


def _synthetic_nuclei(size=256, n=24, seed=0):
    """A deterministic nuclei-like image: Gaussian blobs of varying size plus read noise.

    Generated here so the task has an input that needs no download. It is synthetic and the
    output says so; it is for checking the pipeline, not for drawing biological conclusions.
    """
    import numpy as np
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:size, 0:size]
    img = np.zeros((size, size), float)
    for _ in range(n):
        cy, cx = rng.uniform(12, size - 12, 2)
        r = rng.uniform(5.0, 9.0)
        img += rng.uniform(0.6, 1.0) * np.exp(-(((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * r ** 2)))
    img += rng.normal(0.0, 0.02, img.shape)
    return np.clip(img, 0.0, None)


class ScikitImageSegmentationAdapter(Adapter):
    packages = ("scikit-image", "numpy", "scipy", "imageio")

    def task_bio_cell_segmentation(self, inputs, params):
        import numpy as np
        from scipy import ndimage as ndi
        from skimage import color, data, filters, measure, morphology, segmentation, util

        b64 = inputs.get("image_base64")
        if b64:
            try:
                raw = base64.b64decode(str(b64), validate=True)
            except (binascii.Error, ValueError):
                raise InputError("'image_base64' is not valid base64; encode the image file's bytes") from None
            if not raw:
                raise InputError("'image_base64' decoded to zero bytes")
            if len(raw) > 64 * 1024 * 1024:
                raise InputError("the image exceeds the 64 MB limit of this deployment")
            try:
                import imageio.v3 as iio
                img = iio.imread(io.BytesIO(raw))
            except Exception as e:  # noqa: BLE001
                raise InputError(f"the image could not be decoded (PNG and TIFF are supported here): {e}") from None
            source = "uploaded image"
            image_hash = hashlib.sha256(raw).hexdigest()[:16]
        else:
            name = _enum(inputs, "example_image", EXAMPLES, "synthetic_nuclei")
            if name == "synthetic_nuclei":
                img = _synthetic_nuclei()
                source = "synthetic nuclei image generated locally (24 Gaussian blobs plus noise, fixed seed)"
            else:
                try:
                    img = {"human_mitosis": lambda: data.human_mitosis(),
                           "cells3d_nuclei": lambda: data.cells3d()[30, 1],
                           "coins": lambda: data.coins()}[name]()
                except Exception as e:  # noqa: BLE001
                    raise InputError(
                        f"the scikit-image example '{name}' is downloaded on first use and could not be fetched "
                        f"here ({type(e).__name__}). Use example_image='synthetic_nuclei', which is generated "
                        "locally, or upload your own image.") from None
                source = f"scikit-image example dataset '{name}'"
            image_hash = f"example:{name}"

        img = np.asarray(img)
        if img.ndim == 3 and img.shape[-1] in (3, 4):
            img = color.rgb2gray(img[..., :3])
        elif img.ndim == 3:
            raise InputError(f"the image has shape {img.shape}; this task takes a single 2-D plane, so select one "
                             "channel or z-slice before uploading")
        elif img.ndim != 2:
            raise InputError(f"the image has {img.ndim} dimensions; a 2-D image is required")
        if img.size > MAX_PIXELS:
            raise InputError(f"the image has {img.size} pixels; this deployment segments up to {MAX_PIXELS}")
        img = util.img_as_float(img)

        method = _enum(params, "method", ("otsu_watershed", "otsu"), "otsu_watershed")
        min_area = _num(params, "min_area_px", 25, 1, 10 ** 7, int)
        sigma = _num(params, "gaussian_sigma", 1.0, 0.0, 50.0)

        smooth = filters.gaussian(img, sigma=sigma) if sigma > 0 else img
        threshold = float(filters.threshold_otsu(smooth))
        binary = smooth > threshold
        binary = morphology.remove_small_holes(binary, area_threshold=min_area)
        binary = morphology.remove_small_objects(binary, min_size=min_area)
        if not binary.any():
            return {"outputs": {"method": "Otsu threshold", "source": source, "image_hash": image_hash,
                                "threshold": {"value": threshold, "unit": "normalised intensity"},
                                "n_objects": {"value": 0, "unit": "count"},
                                "objects": [], "image_shape": list(img.shape), "deterministic": True},
                    "warnings": ["Nothing passed the threshold: the image may be empty, inverted, or the smoothing "
                                 "and minimum-area settings may be too aggressive."]}

        if method == "otsu_watershed":
            distance = ndi.distance_transform_edt(binary)
            from skimage.feature import peak_local_max
            coords = peak_local_max(distance, labels=binary, min_distance=max(2, int(np.sqrt(min_area))), exclude_border=False)
            markers = np.zeros(distance.shape, dtype=int)
            for i, (r, c) in enumerate(coords, start=1):
                markers[r, c] = i
            labels = segmentation.watershed(-distance, markers, mask=binary)
        else:
            labels = measure.label(binary)

        props = measure.regionprops(labels, intensity_image=img)
        props = [p for p in props if p.area >= min_area]
        areas = np.array([p.area for p in props], float)
        objects = [{"label": int(p.label), "area_px": int(p.area),
                    "centroid_row_col": [round(float(p.centroid[0]), 2), round(float(p.centroid[1]), 2)],
                    "eccentricity": round(float(p.eccentricity), 4),
                    "equivalent_diameter_px": round(float(p.equivalent_diameter_area), 3),
                    "mean_intensity": round(float(p.intensity_mean), 5),
                    "solidity": round(float(p.solidity), 4)} for p in props]

        overlay = segmentation.mark_boundaries(np.dstack([img] * 3), labels, color=(1, 0, 0))
        import imageio.v3 as iio
        png = iio.imwrite("<bytes>", (np.clip(overlay, 0, 1) * 255).astype(np.uint8), extension=".png")

        return {
            "outputs": {
                "method": ("Gaussian smoothing, Otsu threshold, small-object removal"
                           + (", distance-transform watershed to split touching objects" if method == "otsu_watershed" else "")),
                "source": source,
                "image_hash": image_hash,
                "image_shape": list(img.shape),
                "threshold": {"value": threshold, "unit": "normalised intensity",
                              "description": "Otsu threshold on the smoothed image"},
                "settings": {"method": method, "min_area_px": min_area, "gaussian_sigma": sigma},
                "n_objects": {"value": len(props), "unit": "count"},
                "mean_area_px": {"value": round(float(areas.mean()), 3) if len(areas) else 0.0, "unit": "px^2"},
                "median_area_px": {"value": round(float(np.median(areas)), 3) if len(areas) else 0.0, "unit": "px^2"},
                "total_area_fraction": {"value": round(float(areas.sum() / img.size), 5), "unit": "fraction"},
                "mean_eccentricity": {"value": round(float(np.mean([p.eccentricity for p in props])), 4) if props else None,
                                      "unit": "dimensionless"},
                "objects": objects[:2000],
                "overlay_png_base64": base64.b64encode(png).decode(),
                "deterministic": True,
            },
            "warnings": ["This is classical image analysis, not a learned segmentation model: it has no notion of what "
                         "a cell looks like, only of intensity and shape.",
                         "The object count depends on the threshold, the smoothing and the minimum area as much as on "
                         "the image. Report those settings with any count.",
                         "Areas are in pixels. Without the image's physical scale they cannot be converted to microns."]
            + (["The image is synthetic, generated here from Gaussian blobs. Use it to check the pipeline, not to "
                "draw a biological conclusion."] if source.startswith("synthetic") else [])
            + (["This scikit-image example dataset is downloaded on first use and cached; the segmentation itself "
                "runs locally."] if source.startswith("scikit-image example") else [])
            + ([f"{len(props)} objects were found; the first 2000 measurement rows are returned."] if len(props) > 2000 else []),
        }
