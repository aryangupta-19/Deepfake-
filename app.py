import importlib.util
import sys
import types
from pathlib import Path
from threading import Lock

import cv2
import gradio as gr
import numpy as np
import torch
import yaml
from huggingface_hub import hf_hub_download
from PIL import Image, ImageOps
from torch import nn

from adapters import create_adapter

PROJECT_ROOT = Path(__file__).resolve().parent
DEEPFAKEBENCH_TRAINING = (
    PROJECT_ROOT / ".third_party" / "DeepfakeBench" / "training"
)
CHECKPOINT_PATH = PROJECT_ROOT / ".models" / "xception_best.pth"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
INFERENCE_LOCK = Lock()
UNCERTAINTY_THRESHOLD = 0.60
FACE_DETECTION_THRESHOLD = 0.90
FACE_DETECTION_FALLBACK_THRESHOLD = 0.75


def load_xception_class():
    source_path = DEEPFAKEBENCH_TRAINING / "networks" / "xception.py"
    registry_path = DEEPFAKEBENCH_TRAINING / "utils" / "registry.py"
    if not source_path.is_file() or not registry_path.is_file():
        raise FileNotFoundError(
            "DeepfakeBench v1.0.1 is missing. Follow the setup commands in README.md."
        )

    previous_utils = sys.modules.get("utils")
    utils_package = types.ModuleType("utils")
    utils_package.__path__ = [str(registry_path.parent)]
    sys.modules["utils"] = utils_package
    try:
        registry_spec = importlib.util.spec_from_file_location(
            "utils.registry", registry_path
        )
        if registry_spec is None or registry_spec.loader is None:
            raise ImportError(f"Cannot load DeepfakeBench registry at {registry_path}")
        registry_module = importlib.util.module_from_spec(registry_spec)
        sys.modules["utils.registry"] = registry_module
        registry_spec.loader.exec_module(registry_module)

        model_spec = importlib.util.spec_from_file_location(
            "deepfakebench_xception", source_path
        )
        if model_spec is None or model_spec.loader is None:
            raise ImportError(f"Cannot load DeepfakeBench Xception at {source_path}")
        model_module = importlib.util.module_from_spec(model_spec)
        sys.modules[model_spec.name] = model_module
        model_spec.loader.exec_module(model_module)
        return model_module.Xception
    finally:
        sys.modules.pop("utils.registry", None)
        if previous_utils is None:
            sys.modules.pop("utils", None)
        else:
            sys.modules["utils"] = previous_utils


class DetectorModel(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, data_dict):
        logits, _ = self.model(data_dict["image"])
        return {"cls": logits}


if not CHECKPOINT_PATH.is_file():
    raise FileNotFoundError(
        "DeepfakeBench Xception weights are missing. Follow the setup commands in README.md."
    )

print(f"Loading DeepfakeBench Xception on {DEVICE}...")
Xception = load_xception_class()
backbone = Xception(
    {"mode": "original", "num_classes": 2, "inc": 3, "dropout": False}
)
checkpoint = torch.load(
    CHECKPOINT_PATH, map_location="cpu", weights_only=True
)
backbone_state = {
    key.removeprefix("backbone."): value
    for key, value in checkpoint.items()
    if key.startswith("backbone.")
}
backbone.load_state_dict(backbone_state, strict=True)
detector = DetectorModel(backbone).to(DEVICE).eval()
labels = ["Real", "Fake"]

yunet_path = hf_hub_download(
    "opencv/face_detection_yunet",
    filename="face_detection_yunet_2023mar.onnx",
)
face_detector = cv2.FaceDetectorYN.create(
    yunet_path, "", (320, 320), FACE_DETECTION_THRESHOLD, 0.3, 5000
)

with (PROJECT_ROOT / "configs" / "T2A.yaml").open() as config_file:
    config = yaml.safe_load(config_file)
adapter_config = dict(config["adapter_config"])
adapter = create_adapter(
    model=detector,
    adaptation_method=config["adaptation_method"],
    device=DEVICE,
    **adapter_config,
)


def preprocess_face(image: Image.Image):
    rgb_image = ImageOps.exif_transpose(image).convert("RGB")
    rgb_array = np.asarray(rgb_image)
    height, width = rgb_array.shape[:2]
    face_detector.setInputSize((width, height))
    detector_image = cv2.cvtColor(rgb_array, cv2.COLOR_RGB2BGR)
    _, faces = face_detector.detect(detector_image)
    if faces is None or len(faces) == 0:
        face_detector.setScoreThreshold(FACE_DETECTION_FALLBACK_THRESHOLD)
        try:
            _, faces = face_detector.detect(detector_image)
        finally:
            face_detector.setScoreThreshold(FACE_DETECTION_THRESHOLD)
    if faces is None or len(faces) == 0:
        raise gr.Error(
            "Could not detect a face. Blur, low resolution, or obstruction can hide "
            "facial details; try a higher-resolution image with a more visible face."
        )

    face = max(faces, key=lambda item: item[2] * item[3])
    source_points = face[4:14].reshape(5, 2)[[1, 0, 2, 4, 3]].astype(np.float32)
    target_points = np.array(
        [
            [30.2946, 51.6963],
            [65.5318, 51.5014],
            [48.0252, 71.7366],
            [33.5493, 92.3655],
            [62.7299, 92.2041],
        ],
        dtype=np.float32,
    )
    target_points[:, 0] += 8.0
    target_points *= 256.0 / 112.0
    margin = 256.0 * 0.3 / 2.0
    target_points += margin
    target_points *= 256.0 / (256.0 + 2.0 * margin)

    transform, _ = cv2.estimateAffinePartial2D(
        source_points, target_points, method=cv2.LMEDS
    )
    if transform is None:
        raise gr.Error("Could not align the detected face. Try another image.")

    aligned_face = cv2.warpAffine(rgb_array, transform, (256, 256))
    face_tensor = torch.from_numpy(np.ascontiguousarray(aligned_face))
    face_tensor = face_tensor.permute(2, 0, 1).float().div_(255.0)
    return ((face_tensor - 0.5) / 0.5).unsqueeze(0).to(DEVICE)


def score_verdict(scores):
    label, top_score = max(scores.items(), key=lambda item: item[1])
    percentages = {name: score * 100 for name, score in scores.items()}
    if top_score < UNCERTAINTY_THRESHOLD:
        return (
            f"**Final TTA result: UNCERTAIN** — Real: {percentages['Real']:.1f}%, "
            f"Fake: {percentages['Fake']:.1f}%. Neither score reaches 60%."
        )
    return (
        f"**Final TTA result: {label.upper()}** "
        f"({percentages[label]:.1f}% TTA score; not proof of authenticity)."
    )


def analyze_image(image: Image.Image):
    if image is None:
        raise gr.Error("Upload an image first.")

    with INFERENCE_LOCK:
        image_tensor = preprocess_face(image)
        predictions = adapter.adapt_and_predict({"image": image_tensor})

    score_values = predictions["cls"].softmax(dim=-1)[0].detach().cpu().tolist()
    scores = {label: float(score) for label, score in zip(labels, score_values)}
    percentage_scores = {
        f"{label} (%)": round(score * 100, 1) for label, score in scores.items()
    }
    return score_verdict(scores), percentage_scores


def reset_adaptation():
    with INFERENCE_LOCK:
        adapter.reset()
    return "Adaptation reset to the original pretrained weights.", "No analysis yet.", {}


with gr.Blocks() as demo:
    gr.Markdown("# Deepfake Image Screening")
    gr.Markdown(
        "This uses DeepfakeBench Xception trained on FaceForensics++ and aligns the "
        "largest detected face. T2A adapts from each unlabeled image and retains "
        "updates across uploads until reset. This is not proof of authenticity; "
        "results can be wrong, especially on data unlike FaceForensics++. Images are "
        "processed locally. Percentages are post-TTA softmax scores, not calibrated "
        "probabilities. The final TTA result is Uncertain when neither score reaches 60%."
    )
    with gr.Row():
        image_input = gr.Image(type="pil", label="Upload an image")
        with gr.Column():
            verdict_output = gr.Markdown("Upload an image to analyze.")
            score_output = gr.JSON(label="Post-TTA scores (%) — not calibrated")
    with gr.Row():
        analyze_button = gr.Button("Analyze image", variant="primary")
        reset_button = gr.Button("Reset adaptation")
    reset_status = gr.Markdown()

    analyze_button.click(
        analyze_image,
        inputs=image_input,
        outputs=[verdict_output, score_output],
    )
    reset_button.click(
        reset_adaptation,
        outputs=[reset_status, verdict_output, score_output],
    )


if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=7860, show_error=True)
