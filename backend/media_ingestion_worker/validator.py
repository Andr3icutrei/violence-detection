import cv2
import numpy as np
import onnx
import onnxruntime as ort


def validate_3dcnn_onnx_file(model_path: str) -> None:
    model = onnx.load(model_path)
    onnx.checker.check_model(model)

    session = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
    inputs = session.get_inputs()
    outputs = session.get_outputs()

    if not inputs:
        raise ValueError("ONNX model has no inputs.")
    if not outputs:
        raise ValueError("ONNX model has no outputs.")

    dummy_feeds: dict[str, np.ndarray] = {}
    for inp in inputs:
        if len(inp.shape) != 5:
            raise ValueError(f"Expected 5D input (N, C, T, H, W), got shape {inp.shape}.")
        concrete_shape = [
            dim if isinstance(dim, int) and dim > 0 else (1 if idx == 0 else (3 if idx == 1 else (16 if idx == 2 else 224)))
            for idx, dim in enumerate(inp.shape)
        ]
        dummy_feeds[inp.name] = np.zeros(concrete_shape, dtype=np.float32)

    out_vals = session.run(None, dummy_feeds)
    first_out = out_vals[0]
    if first_out.ndim != 2 or first_out.shape[1] != 2:
        raise ValueError(f"Expected 2D binary classification output (N, 2), got shape {first_out.shape}.")


def extract_video_metadata(video_path: str) -> tuple[float, float]:
    cap = cv2.VideoCapture(video_path)
    try:
        if not cap.isOpened():
            raise ValueError(f"Could not open video file: {video_path}")
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        frame_count = float(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0)
        duration = (frame_count / fps) if fps > 0 else 0.0
        return duration, fps
    finally:
        cap.release()
