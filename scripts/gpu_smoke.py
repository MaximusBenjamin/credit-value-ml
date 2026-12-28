"""Train a tiny net on the GPU. The exit code is 0 only if that works.

scripts/box run <name> --gpu -- python scripts/gpu_smoke.py
"""

import math
import os
import sys

from cvml.config import load_config

STEPS = 200


def fail(reason: str) -> int:
    """Print why the test failed, from ``reason``, and return the exit code 1."""
    print(f"gpu smoke test FAILED: {reason}", file=sys.stderr)
    return 1


def main() -> int:
    """Train the tiny net; the exit code is 0 only if the loss falls on the GPU."""
    try:
        import torch
    except ImportError as error:
        return fail(f"PyTorch is not installed ({error})")
    if not torch.cuda.is_available():
        return fail("no GPU is visible; on the box, start it with `box run --gpu`")

    fraction = float(os.environ.get("CVML_GPU_FRACTION", "0.8"))
    torch.cuda.set_per_process_memory_fraction(fraction)
    torch.set_num_threads(int(os.environ.get("CVML_THREADS", "4")))
    torch.manual_seed(load_config().base_seed)

    x = torch.randn(4096, 16, device="cuda")
    y = x[:, :4].sum(dim=1, keepdim=True)
    net = torch.nn.Sequential(
        torch.nn.Linear(16, 64), torch.nn.SiLU(), torch.nn.Linear(64, 1)
    ).cuda()
    optimiser = torch.optim.AdamW(net.parameters(), lr=1e-2)

    first = last = math.nan
    for step in range(STEPS):
        loss = torch.nn.functional.mse_loss(net(x), y)
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
        last = loss.item()
        if step == 0:
            first = last

    if not (math.isfinite(last) and last < 0.1 * first):
        return fail(f"the loss did not fall: {first:.4f} to {last:.4f}")
    print(
        f"gpu smoke test passed: torch {torch.__version__}, CUDA {torch.version.cuda}, "
        f"{torch.cuda.get_device_name(0)}, memory fraction {fraction}, "
        f"loss {first:.4f} to {last:.4f}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
