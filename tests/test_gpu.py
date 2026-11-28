import torch


def test_gpu_environment():
    assert torch.cuda.is_available(), "GPU is not available"
    print(f"torch Version: {torch.__version__}")
    print(f"CUDA Version: {torch.version.cuda}")
    print("GPU:", torch.cuda.get_device_name(0))
    print("bf16 supported:", torch.cuda.is_bf16_supported())
