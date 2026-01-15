#!/usr/bin/env python3
import argparse
import torch
import torch.nn as nn
import torch.nn.functional as F

class SuperPointNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.relu = nn.ReLU(inplace=True)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        c1, c2, c3, c4, c5, d1 = 64, 64, 128, 128, 256, 256
        # Shared Encoder.
        self.conv1a = nn.Conv2d(1, c1, kernel_size=3, stride=1, padding=1)
        self.conv1b = nn.Conv2d(c1, c1, kernel_size=3, stride=1, padding=1)
        self.conv2a = nn.Conv2d(c1, c2, kernel_size=3, stride=1, padding=1)
        self.conv2b = nn.Conv2d(c2, c2, kernel_size=3, stride=1, padding=1)
        self.conv3a = nn.Conv2d(c2, c3, kernel_size=3, stride=1, padding=1)
        self.conv3b = nn.Conv2d(c3, c3, kernel_size=3, stride=1, padding=1)
        self.conv4a = nn.Conv2d(c3, c4, kernel_size=3, stride=1, padding=1)
        self.conv4b = nn.Conv2d(c4, c4, kernel_size=3, stride=1, padding=1)
        # Detector Head.
        self.convPa = nn.Conv2d(c4, c5, kernel_size=3, stride=1, padding=1)
        self.convPb = nn.Conv2d(c5, 65, kernel_size=1, stride=1, padding=0)
        # Descriptor Head.
        self.convDa = nn.Conv2d(c4, c5, kernel_size=3, stride=1, padding=1)
        self.convDb = nn.Conv2d(c5, d1, kernel_size=1, stride=1, padding=0)

    def forward(self, x):
        # Shared Encoder.
        x = self.relu(self.conv1a(x))
        x = self.relu(self.conv1b(x))
        x = self.pool(x)
        x = self.relu(self.conv2a(x))
        x = self.relu(self.conv2b(x))
        x = self.pool(x)
        x = self.relu(self.conv3a(x))
        x = self.relu(self.conv3b(x))
        x = self.pool(x)
        x = self.relu(self.conv4a(x))
        x = self.relu(self.conv4b(x))
        # Detector Head.
        cPa = self.relu(self.convPa(x))
        semi = self.convPb(cPa)
        # Descriptor Head.
        cDa = self.relu(self.convDa(x))
        desc = self.convDb(cDa)
        dn = torch.norm(desc, p=2, dim=1, keepdim=True)
        desc = desc / (dn + 1e-8)
        return semi, desc


def main():
    parser = argparse.ArgumentParser(description='Export SuperPoint to ONNX')
    parser.add_argument('--weights', default='../../SuperPointPretrainedNetwork/superpoint_v1.pth',
                        help='path to superpoint_v1.pth')
    parser.add_argument('--output', default='../models/superpoint_fixed480x640.onnx',
                        help='output onnx path')
    parser.add_argument('--H', type=int, default=480)
    parser.add_argument('--W', type=int, default=640)
    parser.add_argument('--opset', type=int, default=13)
    args = parser.parse_args()

    if args.H != 480 or args.W != 640:
        raise ValueError("This export is fixed to H=480, W=640 to match C++ inference.")

    device = torch.device('cpu')
    model = SuperPointNet().to(device)
    state = torch.load(args.weights, map_location=device)
    model.load_state_dict(state)
    model.eval()

    dummy = torch.randn(1, 1, args.H, args.W, device=device)

    class ExportWrapper(nn.Module):
        def __init__(self, core_model):
            super().__init__()
            self.core = core_model

        def forward(self, x):
            semi, desc = self.core(x)
            prob = F.softmax(semi, dim=1)
            prob_no_dust = prob[:, :-1, :, :]  # [1,64,Hc,Wc]
            # reshape to full-res heatmap: (1,1,H,W)
            b, _, h8, w8 = prob_no_dust.shape
            heatmap = prob_no_dust.view(b, 8, 8, h8, w8)
            heatmap = heatmap.permute(0, 3, 1, 4, 2).reshape(b, 1, h8 * 8, w8 * 8)
            return heatmap, desc

    wrapper = ExportWrapper(model).to(device)

    torch.onnx.export(
        wrapper,
        dummy,
        args.output,
        export_params=True,
        opset_version=args.opset,
        do_constant_folding=True,
        input_names=['input'],
        output_names=['heatmap', 'desc'],
        dynamic_axes=None,
        verbose=False,
    )
    print(f"Exported ONNX to {args.output}")

if __name__ == '__main__':
    main()
