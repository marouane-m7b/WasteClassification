"""Check that the local PyTorch installation can execute CUDA kernels."""
import torch

if __name__ == "__main__":
    if not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable. Install the CUDA 12.8 PyTorch wheels.")
    device = torch.device("cuda")
    values = torch.ones((32, 32), device=device)
    assert (values @ values).sum().item() == 32768
    print(f"{torch.cuda.get_device_name()} | PyTorch {torch.__version__} | CUDA {torch.version.cuda}")
