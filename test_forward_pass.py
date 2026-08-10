"""
test_forward_pass.py

Verifies the CSRNet model architecture and forward pass.
No dataset required — uses random tensors.

USAGE:
  python test_forward_pass.py
"""

import sys
import os
import torch

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)

from models.csrnet_model import CSRNet


def test_forward_pass():
    print("\n" + "="*55)
    print("  CSRNet Forward Pass Test")
    print("="*55)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"  Device : {device}")

    model = CSRNet(load_weights=False).to(device)
    model.eval()
    print(f"  Parameters: {sum(p.numel() for p in model.parameters()):,}")

    test_cases = [
        (1, 3, 256, 256),   # Square — standard
        (1, 3, 480, 640),   # Landscape
        (1, 3, 224, 224),   # VGG standard
        (1, 3, 512, 512),   # Larger
    ]

    all_pass = True
    for shape in test_cases:
        B, C, H, W = shape
        x = torch.randn(*shape).to(device)
        with torch.no_grad():
            out = model(x)
        exp_H = H // 8
        exp_W = W // 8
        ok    = (out.shape == (B, 1, exp_H, exp_W))
        status = "[PASS]" if ok else "[FAIL]"
        print(f"  {status} Input {str(shape):25s} → Output {str(tuple(out.shape))}")
        if not ok:
            print(f"         Expected: ({B}, 1, {exp_H}, {exp_W})")
            all_pass = False

    # Test gradient flow
    model.train()
    x    = torch.randn(1, 3, 256, 256).to(device)
    gt   = torch.randn(1, 1, 32,  32).to(device)
    out  = model(x)
    loss = torch.nn.MSELoss()(out, gt)
    loss.backward()
    grad_ok = all(p.grad is not None for p in model.parameters() if p.requires_grad)
    status  = "[PASS]" if grad_ok else "[FAIL]"
    print(f"\n  {status} Gradient flow check")
    print(f"  Loss value : {loss.item():.6f}")
    if torch.isnan(loss):
        print("  [FAIL] NaN loss detected!")
        all_pass = False

    print("\n" + "="*55)
    if all_pass:
        print("  ALL TESTS PASSED ✓")
    else:
        print("  SOME TESTS FAILED — check errors above.")
    print("="*55 + "\n")
    return all_pass


if __name__ == '__main__':
    ok = test_forward_pass()
    sys.exit(0 if ok else 1)
