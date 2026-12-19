from cracklens.data import load_photo
import numpy as np
import torch

def to_input(image: np.ndarray, preprocess) -> torch.Tensor:
    """(H, W, 3) float RGB 0-255 -> normalised float32 tensor (3, H, W)."""
    image = preprocess(image).transpose(2, 0, 1)
    return torch.from_numpy(np.ascontiguousarray(image, dtype=np.float32))

def pred_probs(model: torch.nn.Module, image: np.ndarray, preprocess, device: torch.device) -> np.ndarray:
    """Crack probability for every pixel of one photo.

    Args:
        image: (H, W, 3) float32 RGB, values 0-255.
    Returns:
        (H, W) array of probabilities.
    """
    
    # 1. pad bottom and right:
    #    np.pad(image, ((0, -height % 32), (0, -width % 32), (0, 0)), mode="reflect")
    # 2. preprocess, then (H, W, 3) -> float tensor (1, 3, H, W) on device
    # 3. model.eval(); inside torch.no_grad(): sigmoid of the model output
    # 4. take [0, 0], cut back to [:height, :width], move to CPU as numpy

    height, width = image.shape[:2]
    
    padded = np.pad(image, ((0, -height % 32), (0, -width % 32), (0, 0)), mode="reflect")
    x = to_input(padded, preprocess).unsqueeze(0).to(device)
    
    model.eval()
    with torch.no_grad():
        probs = torch.sigmoid(model(x))
    
    return probs[0, 0, :height, :width].cpu().numpy()


if __name__ == "__main__":
    class Check(torch.nn.Module):
        def forward(self, x):
            assert x.shape[2] % 32 == 0 and x.shape[3] % 32 == 0
            return x[:, :1]

    out = pred_probs(Check(), np.zeros((484, 648,3), dtype=np.float32), lambda a: a, torch.device("cpu"))
    assert out.shape == (484, 648)
    print("ok")
    
    
    