import time
import numpy as np
import torch
import torch.nn.functional as F
from torchvision import transforms

from model import ScoutRegressionResNet

# AAPM Report No. 293 conversion constants for pediatric/adult head CT
AAPM_293_ALPHA = 1.9852
AAPM_293_BETA = 0.0486


def calculate_prospective_ssde(predicted_dw_cm: float, console_ctdivol_mgy: float) -> tuple[float, float]:
    """
    Computes size conversion factor f(Dw) and patient-specific SSDE (mGy)
    according to AAPM Report 293.
    """
    conversion_factor = AAPM_293_ALPHA * np.exp(-AAPM_293_BETA * predicted_dw_cm)
    ssde_mgy = conversion_factor * console_ctdivol_mgy
    return float(conversion_factor), float(ssde_mgy)


class RegressionGradCAM:
    """
    Gradient-weighted Class Activation Mapping (Grad-CAM) adapted for
    scalar regression on the final convolutional block (layer4).
    """
    def __init__(self, model: ScoutRegressionResNet):
        self.model = model
        self.model.eval()
        self.activations = None
        self.gradients = None

        target_layer = self.model.resnet.layer4[-1]
        target_layer.register_forward_hook(self._forward_hook)
        target_layer.register_full_backward_hook(self._backward_hook)

    def _forward_hook(self, module, input_tensor, output_tensor):
        self.activations = output_tensor.detach()

    def _backward_hook(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    def generate(self, input_tensor: torch.Tensor) -> tuple[np.ndarray, float]:
        self.model.zero_grad()
        prediction = self.model(input_tensor)
        prediction.backward()

        # Global average pooling of backpropagated gradients
        weights = torch.mean(self.gradients, dim=(2, 3), keepdim=True)
        cam = torch.sum(weights * self.activations, dim=1, keepdim=True)
        cam = F.relu(cam)

        # Bilinear upsampling to native 256x256 resolution
        cam = F.interpolate(cam, size=(256, 256), mode='bilinear', align_corners=False)
        cam = cam.squeeze().cpu().numpy()

        cam_min, cam_max = cam.min(), cam.max()
        if cam_max > cam_min:
            cam = (cam - cam_min) / (cam_max - cam_min)
        else:
            cam = np.zeros_like(cam)

        return cam, float(prediction.item())


def benchmark_cpu_latency(weights_path: str = None, num_runs: int = 100):
    """Measures end-to-end preprocessing + model forward pass latency on CPU."""
    device = torch.device("cpu")
    model = ScoutRegressionResNet(pretrained=False)
    if weights_path:
        model.load_state_dict(torch.load(weights_path, map_location=device, weights_only=True))
    model.to(device)
    model.eval()

    dummy_scout_hu = np.random.randint(-1000, 2000, size=(300, 250)).astype(np.float32)
    resize_transform = transforms.Resize((256, 256), antialias=True)

    latencies_ms = []
    with torch.no_grad():
        for _ in range(num_runs):
            t0 = time.perf_counter()
            clipped = np.clip(dummy_scout_hu, -1000.0, 2000.0)
            norm = (clipped + 1000.0) / 3000.0
            tensor_img = torch.tensor(norm, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
            input_tensor = resize_transform(tensor_img)
            _ = model(input_tensor)
            t1 = time.perf_counter()
            latencies_ms.append((t1 - t0) * 1000.0)

    # Exclude first 5 warm-up runs
    valid_latencies = latencies_ms[5:]
    print(f"End-to-End CPU Inference Latency: {np.mean(valid_latencies):.2f} ± {np.std(valid_latencies):.2f} ms")


if __name__ == "__main__":
    benchmark_cpu_latency()
