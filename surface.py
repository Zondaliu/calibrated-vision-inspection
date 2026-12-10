import numpy as np
from scipy import ndimage
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


MARK_TYPES = ("spot", "scratch")
PLATE_RGB = np.array([0.16, 0.65, 0.69])
MARK_RGB = np.array([0.12, 0.20, 0.22])
CROP_AXIS = np.linspace(-28, 28, 72)


def mark_mask(x, y, kind, rng):
    x = x - rng.uniform(-5, 5)
    y = y - rng.uniform(-5, 5)
    angle = rng.uniform(-np.pi, np.pi)
    major = x * np.cos(angle) + y * np.sin(angle)
    minor = -x * np.sin(angle) + y * np.cos(angle)
    if kind == "scratch":
        a, b = rng.uniform(5, 13), rng.uniform(0.9, 2.8)
    else:
        a, b = rng.uniform(2.5, 7.0), rng.uniform(2.4, 5.2)
    return (major / a) ** 2 + (minor / b) ** 2 <= 1


def mark_features(image):
    gray = image @ np.array([0.2126, 0.7152, 0.0722])
    regions, count = ndimage.label(gray < 0.35)
    if count == 0:
        return [0.0, 0.0, 0.0]
    sizes = np.bincount(regions.ravel())[1:]
    points = np.argwhere(regions == (sizes.argmax() + 1))
    centered = points - points.mean(axis=0)
    axes = np.sqrt(np.linalg.eigvalsh(centered.T @ centered / len(points)).clip(0))
    return [len(points), axes[0], axes[1]]


def synthetic_features(seed, samples_per_class):
    rng = np.random.default_rng(seed)
    x, y = np.meshgrid(CROP_AXIS, CROP_AXIS)
    features, labels = [], []
    for kind in MARK_TYPES:
        for _ in range(samples_per_class):
            mask = mark_mask(x, y, kind, rng)
            image = np.where(mask[..., None], MARK_RGB, PLATE_RGB)
            image = ndimage.gaussian_filter(image, (0.55, 0.55, 0))
            image += rng.normal(0.0, 0.035, image.shape)
            damage = rng.random(x.shape) < 0.009
            image[damage] = rng.choice([0.0, 1.0], size=(damage.sum(), 1))
            features.append(mark_features(image.clip(0, 1)))
            labels.append(kind)
    return features, labels


def classify_mark(crop):
    train_features, train_labels = synthetic_features(120, 90)
    test_features, test_labels = synthetic_features(121, 40)
    model = GridSearchCV(
        make_pipeline(StandardScaler(), SVC()),
        {"svc__C": [0.1, 1, 10, 100], "svc__gamma": [0.01, 0.1, 1]},
        cv=StratifiedKFold(n_splits=4, shuffle=True, random_state=44),
        scoring="f1_macro",
    )
    model.fit(train_features, train_labels)
    test_predictions = model.predict(test_features)
    return {
        "predicted_mark": str(model.predict([mark_features(crop)])[0]),
        "train_samples": len(train_labels),
        "test_samples": len(test_labels),
        "test_class_labels": list(MARK_TYPES),
        "validation_macro_f1": float(model.best_score_),
        "test_macro_f1": float(f1_score(test_labels, test_predictions, average="macro")),
        "test_confusion_matrix": confusion_matrix(test_labels, test_predictions, labels=MARK_TYPES).tolist(),
        "best_parameters": model.best_params_,
    }
