import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
from scipy import ndimage
from scipy.spatial.transform import Rotation

from calibration import calibrate, project
from surface import CROP_AXIS, MARK_RGB, MARK_TYPES, PLATE_RGB, classify_mark, mark_mask
from workpiece import find_plate_corners, segment_plate

matplotlib.use("Agg")
from matplotlib import pyplot as plt


IMAGE_HEIGHT, IMAGE_WIDTH = 520, 720
PLATE_CENTER = np.array([12, 5])
PLATE_SIZE = np.array([160, 100])


def make_scene(mark, rng):
    intrinsic = np.array([[830, 0, 360], [0, 805, 260], [0, 0, 1]])
    rotation = Rotation.from_euler("xyz", [16, -20, 9], degrees=True).as_matrix()
    camera = intrinsic @ np.column_stack((rotation, [4, -10, 590]))
    plane = camera[:, [0, 1, 3]]
    row, col = np.indices((IMAGE_HEIGHT, IMAGE_WIDTH))
    world = project(np.linalg.inv(plane), np.column_stack((col.ravel(), row.ravel())))
    x, y = (world - PLATE_CENTER).reshape(IMAGE_HEIGHT, IMAGE_WIDTH, 2).transpose(2, 0, 1)

    image = np.broadcast_to([0.16, 0.20, 0.24], (IMAGE_HEIGHT, IMAGE_WIDTH, 3)).copy()
    plate = (np.abs(x) < PLATE_SIZE[0] / 2) & (np.abs(y) < PLATE_SIZE[1] / 2)
    distractor = (col - 555) ** 2 + (row - 135) ** 2 < 23**2
    image[plate | distractor] = PLATE_RGB
    image[mark_mask(x, y, mark, rng) & plate] = MARK_RGB
    image *= (0.93 + 0.15 * col / IMAGE_WIDTH)[..., None]
    image = ndimage.gaussian_filter(image, (0.65, 0.65, 0))
    image += rng.normal(0, 0.02, image.shape)
    damaged = rng.random(row.shape) < 0.008
    image[damaged] = rng.choice([0.0, 1.0], size=(damaged.sum(), 1))

    # Calibration correspondences come from a separate 3D target.
    world_points = np.array([
        [px, py, pz] for px in (-130, -40, 50, 125)
        for py in (-100, 0, 95) for pz in (0, 55)
    ])
    observed = project(camera, world_points) + rng.normal(0, 0.32, (len(world_points), 2))
    return image.clip(0, 1), world_points, observed


def rectify_crop(image, plane, center):
    x, y = np.meshgrid(CROP_AXIS + center[0], CROP_AXIS + center[1])
    pixels = project(plane, np.column_stack((x.ravel(), y.ravel())))
    coordinates = pixels[:, ::-1].T
    channels = [ndimage.map_coordinates(channel, coordinates, order=1) for channel in image.transpose(2, 0, 1)]
    return np.column_stack(channels).reshape(*x.shape, 3)


def plot_results(output_dir, image, mask, corners, dimensions, crop, mark, observed, reprojected):
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
    for axis, data, title in zip(
        axes.flat,
        (image, mask, image, crop),
        (
            "1. Synthetic camera image",
            "2. Segmented plate",
            f"3. Measured plate · {dimensions[0]:.1f} × {dimensions[1]:.1f} mm",
            f"4. Rectified surface · {mark}",
        ),
    ):
        axis.imshow(data, cmap="gray")
        axis.set_title(title, loc="left")
        axis.set_axis_off()
    polygon = np.vstack((corners, corners[0]))
    axes[1, 0].plot(*polygon.T, color="#fcd46a", linewidth=1.8, marker="o", markersize=4)
    fig.savefig(output_dir / "inspection.png", dpi=150)
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(7, 4), layout="constrained")
    axis.scatter(*observed.T, color="#00516c", s=18, label="Observed")
    errors = 35 * (reprojected - observed)
    axis.quiver(*observed.T, *errors.T, angles="xy", scale_units="xy", scale=1, color="#bf4a1b", label="Residual ×35")
    axis.set(title="Calibration residuals", xlabel="u (px)", ylabel="v (px)", aspect="equal")
    axis.invert_yaxis()
    axis.legend()
    fig.savefig(output_dir / "calibration.png", dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Run the calibrated plate inspection demo.")
    parser.add_argument("--mark", choices=MARK_TYPES, default="scratch")
    parser.add_argument("--output-dir", type=Path, default=Path("runs/demo"))
    args = parser.parse_args()

    rng = np.random.default_rng(42)
    image, world, observed = make_scene(args.mark, rng)
    camera, reprojected, calibration = calibrate(world, observed)
    plane = camera[:, [0, 1, 3]]

    mask = segment_plate(image, rng)
    corners = find_plate_corners(mask, rng)
    metric_corners = project(np.linalg.inv(plane), corners)
    edges = np.linalg.norm(metric_corners - np.roll(metric_corners, 1, axis=0), axis=1)
    dimensions = np.sort((edges[:2] + edges[2:]) / 2)[::-1]
    crop = rectify_crop(image, plane, metric_corners.mean(axis=0))
    classification = classify_mark(crop)

    report = {
        "scene": "synthetic",
        "calibration": calibration,
        "plate": {
            "nominal_dimensions_mm": PLATE_SIZE.tolist(),
            "measured_dimensions_mm": dimensions.tolist(),
            "absolute_dimension_error_mm": np.abs(dimensions - PLATE_SIZE).tolist(),
            "corners_uv_px": corners.tolist(),
            "corners_xy_mm": metric_corners.tolist(),
        },
        "surface": {"actual_mark": args.mark, **classification},
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    plot_results(
        args.output_dir, image, mask, corners, dimensions, crop,
        classification["predicted_mark"], observed, reprojected,
    )
    np.savetxt(
        args.output_dir / "calibration_points.csv", np.column_stack((world, observed)),
        delimiter=",", header="x,y,z,u,v", comments="", fmt="%.9f",
    )
    (args.output_dir / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Mean calibration reprojection error: {calibration['mean_reprojection_error_px']:.3f} px")
    print(f"Measured plate: {dimensions[0]:.2f} × {dimensions[1]:.2f} mm")
    print(f"Surface mark: {classification['predicted_mark']} (actual: {args.mark})")
    print(f"Saved artifacts to {args.output_dir}")


if __name__ == "__main__":
    main()
