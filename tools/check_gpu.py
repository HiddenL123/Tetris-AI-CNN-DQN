
# Support direct file execution as well as python -m from the repository root.
if __package__ in (None, ""):
    import sys as _sys
    from pathlib import Path as _Path
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
import torch

# Check if CUDA (GPU) is available
print(torch.version.cuda)        # Should print a CUDA version, e.g., '12.2'
print(torch.backends.cudnn.enabled)  # Should be True
print(torch.cuda.is_available())     # Should be True if GPU is accessible
# Check which device PyTorch will use
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(device)  # Outputs 'cuda' or 'cpu'

# Optional: see GPU name
if torch.cuda.is_available():
    print(torch.cuda.get_device_name(0))