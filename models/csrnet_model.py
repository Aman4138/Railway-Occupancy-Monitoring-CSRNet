"""
CSRNet Model Implementation
VGG16 frontend + dilated convolution backend for density map regression.
Compatible with PyTorch >= 2.0
"""

import torch
import torch.nn as nn
import torchvision.models as models


class CSRNet(nn.Module):
    """
    CSRNet: Dilated Convolutional Neural Networks for Understanding
    the Highly Congested Scenes.

    Architecture:
      - Frontend: VGG16 first 10 conv layers (up to pool3)
      - Backend: Dilated convolutions for density regression
    """

    def __init__(self, load_weights=False):
        super(CSRNet, self).__init__()

        # Frontend: VGG16 layers 0..22 (conv1_1 through pool3, inclusive)
        # Output stride = 8 relative to input (3 max-pools)
        self.frontend_feat = [64, 64, 'M', 128, 128, 'M', 256, 256, 256, 'M', 512, 512, 512]
        self.backend_feat  = [512, 256, 128, 64]

        self.frontend = self._make_frontend(self.frontend_feat)
        self.backend  = self._make_backend(self.backend_feat)

        # Final 1x1 conv → single channel density map
        self.output_layer = nn.Conv2d(64, 1, kernel_size=1)

        if load_weights:
            self._load_vgg16_weights()
        else:
            self._initialize_weights()

    # ------------------------------------------------------------------
    def _make_frontend(self, cfg):
        """Build frontend layers from VGG-style config."""
        layers = []
        in_channels = 3
        for v in cfg:
            if v == 'M':
                layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
            else:
                layers += [
                    nn.Conv2d(in_channels, v, kernel_size=3, padding=1),
                    nn.ReLU(inplace=True),
                ]
                in_channels = v
        return nn.Sequential(*layers)

    def _make_backend(self, cfg):
        """Build backend with dilated convolutions (dilation=2)."""
        layers = []
        in_channels = 512
        for v in cfg:
            layers += [
                nn.Conv2d(in_channels, v, kernel_size=3, padding=2, dilation=2),
                nn.ReLU(inplace=True),
            ]
            in_channels = v
        return nn.Sequential(*layers)

    # ------------------------------------------------------------------
    def forward(self, x):
        x = self.frontend(x)
        x = self.backend(x)
        x = self.output_layer(x)
        return x

    # ------------------------------------------------------------------
    def _load_vgg16_weights(self):
        """Load pretrained VGG16 weights into CSRNet frontend."""
        try:
            vgg16 = models.vgg16(weights=models.VGG16_Weights.IMAGENET1K_V1)
        except Exception:
            # Fallback for older torchvision
            vgg16 = models.vgg16(pretrained=True)

        vgg_features = list(vgg16.features.children())
        # VGG16 features[0..22] map to our frontend layers
        # (conv1_1 … pool3) → indices 0..22 in vgg16.features
        vgg_layers = [l for l in vgg_features if not isinstance(l, nn.MaxPool2d)]

        csrnet_conv_layers = [
            l for l in self.frontend.children()
            if isinstance(l, nn.Conv2d)
        ]

        for csrnet_l, vgg_l in zip(csrnet_conv_layers, vgg_layers):
            if isinstance(vgg_l, nn.Conv2d):
                csrnet_l.weight.data.copy_(vgg_l.weight.data)
                csrnet_l.bias.data.copy_(vgg_l.bias.data)

        print("[CSRNet] VGG16 pretrained weights loaded into frontend.")

    def _initialize_weights(self):
        """Kaiming He initialization for all conv layers."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
        print("[CSRNet] Weights initialized with Kaiming Normal.")


# ------------------------------------------------------------------
# Quick sanity test
# ------------------------------------------------------------------
if __name__ == '__main__':
    model = CSRNet(load_weights=False)
    model.eval()
    dummy = torch.randn(1, 3, 256, 256)
    with torch.no_grad():
        out = model(dummy)
    print(f"Input  : {dummy.shape}")
    print(f"Output : {out.shape}")
    # Expected output spatial size = input / 8  →  256/8 = 32
    # So output should be [1, 1, 32, 32]
    assert out.shape == (1, 1, 32, 32), f"Unexpected output shape: {out.shape}"
    print("[PASS] CSRNet forward pass verified.")
