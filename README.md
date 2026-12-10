# Calibrated Vision Inspection

I wanted to see whether I could measure a flat part from an oblique camera image and identify a mark on its surface. This project combines camera calibration, segmentation, robust line fitting and SVM classification from my KIT Machine Vision exercises in one reproducible inspection demo.

![Four-step inspection demo](results/inspection.png)

## What the pipeline does

| Step | Method | Output |
|---|---|---|
| Calibrate the camera | Fit a linear pinhole camera from known 3D points and their observed image coordinates. Decompose the result into intrinsics and pose. | Camera matrix and reprojection errors |
| Isolate the plate | Apply Gaussian smoothing and Lab K-means clustering. Keep the largest component of the plate color. | Plate mask with the same-color distractor removed |
| Recover the geometry | Use Sobel gradients and Hough peaks to locate the four edges. Refine each line with RANSAC and total least squares, then intersect the lines. | Four corners and length and width in millimeters |
| Classify the surface mark | Rectify a patch around the measured center. Classify the largest dark component using its area and principal-axis spread. | Spot or scratch |

The linear calibration follows the projection-matrix fit in the original Tsai exercise, with SVD for the homogeneous solve and RQ for decomposition. The inspection demo uses scikit-image for Hough voting and peak detection, SciPy for component labeling, and scikit-learn for the SVM. The color clustering and robust line refinement are implemented in the project.

## Demo results

| Measurement | Result |
|---|---:|
| Mean reprojection error on 24 synthetic correspondences | 0.328 px |
| Measured plate dimensions | 159.16 × 99.19 mm |
| Nominal plate dimensions | 160 × 100 mm |
| Surface classifier macro-F1 on 80 held-out synthetic patches | 0.9625 |

The calibration implementation also reproduces the mean reprojection error of **3.34 px** on the 16 correspondences from my original exercise. Those correspondences are course material and are not included here. The [calibration plot](results/calibration.png), [example correspondences](results/calibration_points.csv), and [full metrics](results/metrics.json) are from the synthetic demo.

## Run locally

```powershell
python -m pip install -r requirements.txt
python demo.py
python demo.py --mark spot --output-dir runs/spot
python calibration.py results/calibration_points.csv
```

The default demo saves its images, correspondence CSV and JSON metrics to `runs/demo/`. The standalone calibration command accepts a CSV with a header and columns `x,y,z,u,v`. Supply non-coplanar world points and their corresponding pixel coordinates, with `u` horizontal and `v` vertical.

The included demo generates its own images and uses a pinhole camera, a known flat measurement plane, a teal plate and one mark near the center. The classifier distinguishes two simulated mark types. The measurement and classification results describe this simulation. Real-camera validation would require lens calibration, physical reference dimensions, and representative defect images.
