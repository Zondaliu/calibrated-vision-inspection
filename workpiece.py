from itertools import product

import numpy as np
from scipy import ndimage
from skimage.color import rgb2lab
from skimage.transform import hough_line, hough_line_peaks


def gaussian_kernel(sigma):
    radius = int(np.ceil(3 * sigma))
    axis = np.arange(-radius, radius + 1)
    weights = np.exp(-(axis**2) / (2 * sigma**2))
    return weights / weights.sum()


def segment_plate(image, rng):
    weights = gaussian_kernel(1.0)
    smoothed = ndimage.convolve1d(image, weights, axis=0, mode="reflect")
    smoothed = ndimage.convolve1d(smoothed, weights, axis=1, mode="reflect")
    colors = rgb2lab(smoothed).reshape(-1, 3)
    sample = colors[rng.choice(len(colors), size=8000, replace=False)]

    # Fit four color clusters on a pixel sample, then label the full image.
    centers = [sample[rng.integers(len(sample))]]
    for _ in range(3):
        distances = ((sample[:, None, :] - centers) ** 2).sum(axis=2).min(axis=1)
        centers.append(sample[rng.choice(len(sample), p=distances / distances.sum())])
    centers = np.array(centers)
    for _ in range(30):
        assignments = ((sample[:, None, :] - centers) ** 2).sum(axis=2).argmin(axis=1)
        updated = centers.copy()
        for index in range(len(centers)):
            members = sample[assignments == index]
            if len(members):
                updated[index] = members.mean(axis=0)
        if np.allclose(updated, centers):
            break
        centers = updated

    # The demo plate is teal. Select the most green-shifted Lab centroid.
    cluster = np.argmin(centers[:, 1])
    labels = ((colors[:, None, :] - centers) ** 2).sum(axis=2).argmin(axis=1)
    mask = labels.reshape(image.shape[:2]) == cluster
    regions, count = ndimage.label(mask)
    if count == 0:
        raise ValueError("No plate region was detected.")
    areas = np.bincount(regions.ravel())[1:]
    plate = regions == (areas.argmax() + 1)
    return ndimage.binary_fill_holes(plate)


def fit_tls(points):
    center = points.mean(axis=0)
    offsets = points - center
    _, vectors = np.linalg.eigh(offsets.T @ offsets)
    normal = vectors[:, 0]
    return np.r_[normal, -normal @ center]


def fit_ransac(points, rng, threshold=0.85, trials=160):
    if len(points) < 2:
        raise ValueError("Each edge needs at least two supporting pixels.")
    best_inliers = np.zeros(len(points), dtype=bool)
    for _ in range(trials):
        first, second = points[rng.choice(len(points), size=2, replace=False)]
        delta = second - first
        normal = np.array([-delta[1], delta[0]]) / np.linalg.norm(delta)
        inliers = np.abs((points - first) @ normal) <= threshold
        if inliers.sum() > best_inliers.sum():
            best_inliers = inliers
    return fit_tls(points[best_inliers])


def find_plate_corners(mask, rng):
    gx = ndimage.sobel(mask.astype(float), axis=1)
    gy = ndimage.sobel(mask.astype(float), axis=0)
    edges = np.hypot(gx, gy) > 2
    # Keep one boundary band on the object side of the mask.
    edges &= mask
    row, col = np.nonzero(edges)
    points = np.column_stack((col, row))

    accumulator, angles, distances = hough_line(edges)
    _, angles, distances = hough_line_peaks(
        accumulator, angles, distances, min_distance=18, min_angle=10, num_peaks=4
    )
    if len(angles) != 4:
        raise ValueError(f"Expected four dominant edges, found {len(angles)}.")

    lines = []
    for angle, distance in zip(angles, distances):
        normal = np.array([np.cos(angle), np.sin(angle)])
        nearby = points[np.abs(points @ normal - distance) <= 3.0]
        lines.append(fit_ransac(nearby, rng))
    lines = np.array(lines)

    # Group opposite edges by the similarity of their unit line normals.
    pairings = ((0, 1, 2, 3), (0, 2, 1, 3), (0, 3, 1, 2))
    normal_similarity = np.abs(lines[:, :2] @ lines[:, :2].T)
    a, b, c, d = max(pairings, key=lambda p: normal_similarity[p[0], p[1]] + normal_similarity[p[2], p[3]])
    corners = []
    for i, j in product((a, b), (c, d)):
        pair = lines[[i, j]]
        if abs(np.linalg.det(pair[:, :2])) < 0.1:
            raise ValueError("Adjacent plate edges are almost parallel.")
        corners.append(np.linalg.solve(pair[:, :2], -pair[:, 2]))
    corners = np.array(corners)
    around_center = corners - corners.mean(axis=0)
    order = np.argsort(np.arctan2(around_center[:, 1], around_center[:, 0]))
    return corners[order]
