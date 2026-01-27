import argparse
import os
import torch
import torch.nn as nn
from torch.onnx import TrainingMode

# SuperPoint descriptor-only network
class SuperPointDesc(nn.Module):
    def __init__(self, align_corners=False):
        super().__init__()
        self.align_corners = align_corners
        relu = nn.ReLU(inplace=True)
        pool = nn.MaxPool2d(kernel_size=2, stride=2)
        c1, c2, c3, c4, c5, d1 = 64, 64, 128, 128, 256, 256
        self.conv1a = nn.Conv2d(1, c1, 3, 1, 1)
        self.conv1b = nn.Conv2d(c1, c1, 3, 1, 1)
        self.conv2a = nn.Conv2d(c1, c2, 3, 1, 1)
        self.conv2b = nn.Conv2d(c2, c2, 3, 1, 1)
        self.conv3a = nn.Conv2d(c2, c3, 3, 1, 1)
        self.conv3b = nn.Conv2d(c3, c3, 3, 1, 1)
        self.conv4a = nn.Conv2d(c3, c4, 3, 1, 1)
        self.conv4b = nn.Conv2d(c4, c4, 3, 1, 1)
        self.convDa = nn.Conv2d(c4, c5, 3, 1, 1)
        self.convDb = nn.Conv2d(c5, d1, 1, 1, 0)
        self.relu = relu
        self.pool = pool

    def forward(self, x, keypoints):
        # x: (1,1,H,W); keypoints: (1,1,M,2) pixel coords (x,y)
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
        cDa = self.relu(self.convDa(x))
        desc = self.convDb(cDa)  # (1,256,H/8,W/8)
        # normalize descriptor map channel-wise
        dn = torch.norm(desc, p=2, dim=1, keepdim=True) + 1e-8
        desc = desc / dn
        # normalize keypoints to [-1,1]
        W = x.shape[3] * 8  # original width
        H = x.shape[2] * 8  # original height
        kp = keypoints.clone()
        kp[..., 0] = kp[..., 0] / (W / 2.0) - 1.0
        kp[..., 1] = kp[..., 1] / (H / 2.0) - 1.0
        # grid_sample expects (N, H_out, W_out, 2)
        sampled = torch.nn.functional.grid_sample(
            desc, kp, mode='bilinear', padding_mode='zeros', align_corners=self.align_corners
        )  # (1,256,1,M)
        sampled = sampled.squeeze(2)  # (1,256,M)
        # column-wise L2 norm
        dn2 = torch.norm(sampled, p=2, dim=1, keepdim=True) + 1e-8
        sampled = sampled / dn2
        return sampled


def load_weights(model, path):
    state = torch.load(path, map_location='cpu')
    # drop detector head weights
    state = {k: v for k, v in state.items() if not k.startswith(('convPa', 'convPb'))}
    missing, unexpected = model.load_state_dict(state, strict=True)
    if missing or unexpected:
        raise RuntimeError(f'State dict mismatch: missing {missing}, unexpected {unexpected}')
    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--weights', default='SuperPointPretrainedNetwork/superpoint_v1.pth')
    parser.add_argument('--output', default='desc_testing/output/superpoint_desc_kp.onnx')
    parser.add_argument('--opset', type=int, default=16)
    parser.add_argument('--align_corners', action='store_true', help='use align_corners=True (default False)')
    args = parser.parse_args()

    model = SuperPointDesc(align_corners=args.align_corners)
    load_weights(model, args.weights)
    model.eval()

    dummy_input = torch.randn(1, 1, 120, 160)
    dummy_kp = torch.tensor([[[[10.0, 10.0]]]], dtype=torch.float32)

    os.makedirs(os.path.dirname(args.output), exist_ok=True)

    with torch.inference_mode():
        torch.onnx.export(
            model,
            (dummy_input, dummy_kp),
            args.output,
            input_names=['input', 'keypoints'],
            output_names=['desc'],
            dynamic_axes={'input': {2: 'H', 3: 'W'}, 'keypoints': {2: 'M'}, 'desc': {2: 'M'}},
            opset_version=args.opset,
            do_constant_folding=False,
            training=TrainingMode.EVAL,
        )
    print(f'Exported ONNX to {args.output} (opset {args.opset}, align_corners={args.align_corners})')


if __name__ == '__main__':
    main()
