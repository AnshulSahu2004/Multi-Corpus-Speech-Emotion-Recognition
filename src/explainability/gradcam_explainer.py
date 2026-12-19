"""Grad-CAM for the final convolutional layer of CNN-BiLSTM-attention."""
from __future__ import annotations

import torch
import torch.nn.functional as F


def gradcam(model, spectrogram: torch.Tensor, class_index: int | None = None):
    """Return (probabilities, class_index, Grad-CAM map, temporal attention).

    The Grad-CAM map is resized to the input mel/time grid. Temporal attention
    is returned separately because it is a different model quantity.
    """
    if spectrogram.ndim == 3:
        spectrogram = spectrogram.unsqueeze(0)
    activations, gradients = {}, {}
    layer = model.get_last_conv_layer()
    def save_activation(_module, _inputs, output):
        activations["value"] = output

    def save_gradient(_module, _grad_input, grad_output):
        gradients["value"] = grad_output[0]

    forward_handle = layer.register_forward_hook(save_activation)
    backward_handle = layer.register_full_backward_hook(save_gradient)
    try:
        model.eval()
        model.zero_grad(set_to_none=True)
        logits, attention = model(spectrogram, return_attention=True)
        probs = torch.softmax(logits, dim=-1)
        if class_index is None:
            class_index = int(probs[0].argmax().item())
        logits[0, int(class_index)].backward()
        act, grad = activations["value"], gradients["value"]
        weights = grad.mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((weights * act).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=spectrogram.shape[-2:], mode="bilinear", align_corners=False)
        cam = cam[0, 0]
        cam = cam / cam.max().clamp_min(1e-12)
        return probs.detach()[0].cpu().numpy(), int(class_index), cam.detach().cpu().numpy(), attention.detach().cpu().numpy()
    finally:
        forward_handle.remove()
        backward_handle.remove()
