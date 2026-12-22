import csv
import os
from pathlib import Path

import torch
from torch import nn
from torchvision.models import mobilenet_v2

from .preprocessing import IMAGE_SIZE, PREPROCESSING


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CHECKPOINT = ROOT / "models" / "experiment_best_model.pth"
LIMITS = [
    "Prévu pour une seule pièce visible par image.",
    "Les photos TrashNet ont été prises principalement sur fond blanc.",
    "Les objets en verre et en plastique peuvent être confondus.",
]


def build_model(architecture, class_count):
    if architecture == "mobilenet_v2":
        network = mobilenet_v2(weights=None)
        network.classifier[1] = nn.Linear(network.last_channel, class_count)
        return network
    if architecture == "cnn":
        return nn.Sequential(
            nn.Conv2d(3, 24, 5, stride=2, padding=2),
            nn.BatchNorm2d(24), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(24, 48, 3, stride=2, padding=1),
            nn.BatchNorm2d(48), nn.ReLU(),
            nn.Conv2d(48, 96, 3, stride=2, padding=1),
            nn.BatchNorm2d(96), nn.ReLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten(),
            nn.Linear(96, class_count),
        )
    raise ValueError(f"Architecture inconnue : {architecture}")


def load_model():
    path = Path(os.environ.get("WASTE_MODEL_PATH", DEFAULT_CHECKPOINT))
    if not path.is_file():
        raise FileNotFoundError(f"Modèle introuvable : {path}. Exécuter le notebook d'entraînement.")
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if (checkpoint["image_size"], checkpoint["preprocessing"]) != (IMAGE_SIZE, PREPROCESSING):
        raise ValueError("Le prétraitement du modèle est incompatible avec l'API.")
    classes = checkpoint["classes"]
    architecture = checkpoint["architecture"]
    network = build_model(architecture, len(classes))
    network.load_state_dict(checkpoint["state_dict"])
    network.eval()

    variant = checkpoint.get("variant", architecture)
    metrics = {}
    metrics_file = ROOT / "results" / "experiments" / "test_inference_metrics.csv"
    if path.resolve() == DEFAULT_CHECKPOINT.resolve() and metrics_file.is_file():
        with metrics_file.open(encoding="utf-8", newline="") as stream:
            row = next(csv.DictReader(stream), {})
        if row.get("variant") == variant:
            metrics = {key: float(value) for key, value in row.items() if key.startswith("test_")}

    info = {
        "framework": "PyTorch",
        "architecture": architecture,
        "variant": variant,
        "classes": classes,
        "inference": "horizontal_flip_average",
        "image_size": IMAGE_SIZE,
        "preprocessing": PREPROCESSING,
        "metrics": metrics,
        "limits": LIMITS,
        "disclosure": "Cette prédiction est générée par un modèle d'intelligence artificielle.",
    }
    return network, info


@torch.inference_mode()
def predict_probabilities(network, inputs):
    """Average probabilities from the image and its horizontal reflection."""
    original, mirrored = network(torch.cat((inputs, inputs.flip(-1)))).softmax(1).chunk(2)
    return (original + mirrored) / 2
