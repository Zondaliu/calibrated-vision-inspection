import argparse
import json

import numpy as np
from scipy.linalg import rq


def fit_camera(world, pixels):
    """Fit a 3x4 pinhole camera from non-coplanar (X, Y, Z) and (u, v) pairs."""
    world = np.asarray(world, dtype=float)
    pixels = np.asarray(pixels, dtype=float)
    if world.ndim != 2 or world.shape[1] != 3 or pixels.shape != (len(world), 2):
        raise ValueError("Expected matched Nx3 world and Nx2 image coordinates.")
    if len(world) < 6 or not (np.isfinite(world).all() and np.isfinite(pixels).all()):
        raise ValueError("Provide at least six finite correspondences.")

    points = np.column_stack((world, np.ones(len(world))))
    zeros = np.zeros_like(points)
    u, v = pixels.T
    design = np.vstack((
        np.hstack((points, zeros, -u[:, None] * points)),
        np.hstack((zeros, points, -v[:, None] * points)),
    ))
    # SVD solves the same least-squares system as the eigenvector of A.T @ A.
    _, singular_values, vectors = np.linalg.svd(design, full_matrices=False)
    if singular_values[-2] <= singular_values[0] * np.finfo(float).eps * max(design.shape):
        raise ValueError("Calibration requires a non-degenerate set of 3D points.")
    camera = vectors[-1].reshape(3, 4)
    if np.linalg.det(camera[:, :3]) < 0:
        camera = -camera
    intrinsic, rotation = rq(camera[:, :3])
    signs = np.diag(np.sign(np.diag(intrinsic)))
    intrinsic = intrinsic @ signs
    rotation = signs @ rotation
    if np.any(np.isclose(np.diag(intrinsic), 0.0, atol=1e-14)):
        raise ValueError("Could not recover a nonsingular pinhole camera.")
    translation = np.linalg.solve(intrinsic, camera[:, 3])
    intrinsic = intrinsic / intrinsic[2, 2]
    return intrinsic, rotation, translation


def project(matrix, points):
    points = np.atleast_2d(points)
    homogeneous = np.column_stack((points, np.ones(len(points))))
    mapped = homogeneous @ matrix.T
    if np.any(np.isclose(mapped[:, -1], 0.0, atol=1e-12)):
        raise ValueError("Projection is undefined at zero homogeneous depth.")
    return mapped[:, :-1] / mapped[:, -1, None]


def calibrate(world, pixels):
    intrinsic, rotation, translation = fit_camera(world, pixels)
    matrix = intrinsic @ np.column_stack((rotation, translation))
    reprojected = project(matrix, world)
    errors = np.linalg.norm(reprojected - pixels, axis=1)
    report = {
        "points": len(world),
        "mean_reprojection_error_px": float(errors.mean()),
        "rms_reprojection_error_px": float(np.sqrt(np.mean(errors**2))),
        "rotation_determinant": float(np.linalg.det(rotation)),
        "intrinsic_matrix": intrinsic.tolist(),
        "rotation": rotation.tolist(),
        "translation": translation.tolist(),
    }
    return matrix, reprojected, report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Calibrate from a CSV with columns x,y,z,u,v and a header.")
    parser.add_argument("correspondences")
    args = parser.parse_args()
    pairs = np.loadtxt(args.correspondences, delimiter=",", skiprows=1, ndmin=2)
    if pairs.shape[1] != 5:
        parser.error("Expected five columns in order x,y,z,u,v.")
    try:
        _, _, report = calibrate(pairs[:, :3], pairs[:, 3:])
    except ValueError as error:
        parser.error(str(error))
    print(json.dumps(report, indent=2))
