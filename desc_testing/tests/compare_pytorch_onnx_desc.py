import argparse
import numpy as np
import cv2
import torch
import onnxruntime as ort
from pathlib import Path

# ---------- Model (descriptor only) ----------
class SuperPointDesc(torch.nn.Module):
    def __init__(self, align_corners=False):
        super().__init__()
        self.align_corners = align_corners
        relu = torch.nn.ReLU(inplace=True)
        pool = torch.nn.MaxPool2d(kernel_size=2, stride=2)
        c1, c2, c3, c4, c5, d1 = 64, 64, 128, 128, 256, 256
        self.conv1a = torch.nn.Conv2d(1, c1, 3, 1, 1)
        self.conv1b = torch.nn.Conv2d(c1, c1, 3, 1, 1)
        self.conv2a = torch.nn.Conv2d(c1, c2, 3, 1, 1)
        self.conv2b = torch.nn.Conv2d(c2, c2, 3, 1, 1)
        self.conv3a = torch.nn.Conv2d(c2, c3, 3, 1, 1)
        self.conv3b = torch.nn.Conv2d(c3, c3, 3, 1, 1)
        self.conv4a = torch.nn.Conv2d(c3, c4, 3, 1, 1)
        self.conv4b = torch.nn.Conv2d(c4, c4, 3, 1, 1)
        self.convDa = torch.nn.Conv2d(c4, c5, 3, 1, 1)
        self.convDb = torch.nn.Conv2d(c5, d1, 1, 1, 0)
        self.relu = relu
        self.pool = pool

    def forward(self, x, keypoints):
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
        desc = self.convDb(cDa)
        desc = desc / (torch.norm(desc, p=2, dim=1, keepdim=True) + 1e-8)
        W = x.shape[3] * 8
        H = x.shape[2] * 8
        kp = keypoints.clone()
        kp[..., 0] = kp[..., 0] / (W / 2.0) - 1.0
        kp[..., 1] = kp[..., 1] / (H / 2.0) - 1.0
        sampled = torch.nn.functional.grid_sample(desc, kp, mode='bilinear', padding_mode='zeros', align_corners=self.align_corners)
        sampled = sampled.squeeze(2)
        sampled = sampled / (torch.norm(sampled, p=2, dim=1, keepdim=True) + 1e-8)
        return sampled


def load_weights(model, path):
    state = torch.load(path, map_location='cpu')
    state = {k: v for k, v in state.items() if not k.startswith(('convPa', 'convPb'))}
    model.load_state_dict(state, strict=True)
    return model


def fast_keypoints(img, max_points, border_remove):
    detector = cv2.FastFeatureDetector_create(threshold=25, nonmaxSuppression=True, type=cv2.FAST_FEATURE_DETECTOR_TYPE_9_16)
    kps = detector.detect((img * 255).astype(np.uint8))
    # FAST 本身确定性；排序: response↓, x↑, y↑
    kps = sorted(kps, key=lambda k: (-k.response, k.pt[0], k.pt[1]))
    pts = []
    H, W = img.shape
    for kp in kps:
        x, y = kp.pt
        if x < border_remove or x >= W - border_remove:
            continue
        if y < border_remove or y >= H - border_remove:
            continue
        pts.append((x, y))
        if len(pts) >= max_points:
            break
    pts = np.array(pts, dtype=np.float32)
    return pts


def cosine_diff(a, b):
    # a,b shape (D,N) both normalized
    cos = np.sum(a * b, axis=0)
    return 1 - cos  # smaller is better


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--image', required=True)
    parser.add_argument('--onnx', required=True)
    parser.add_argument('--weights', default='SuperPointPretrainedNetwork/superpoint_v1.pth')
    parser.add_argument('--max_points', type=int, default=200)
    parser.add_argument('--align_corners', action='store_true', help='use align_corners=True for torch and ORT inputs')
    parser.add_argument('--seed', type=int, default=12345)
    parser.add_argument('--border_remove', type=int, default=4)
    parser.add_argument('--dump_prefix', type=str, default=None, help='if set, dump baseline desc/kp for C++ comparison')
    args = parser.parse_args()

    np.random.seed(args.seed)

    img = cv2.imread(args.image, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(args.image)
    img = img.astype(np.float32) / 255.0
    H, W = img.shape
    if H % 8 != 0 or W % 8 != 0:
        print(f"[WARN] Input size {H}x{W} not multiple of 8; descriptor grid will be floor-divided.")

    pts = fast_keypoints(img, args.max_points, args.border_remove)
    if pts.shape[0] == 0:
        print('No keypoints after border filtering; skip comparison.')
        return

    keypoints = pts.reshape(1, 1, -1, 2).astype(np.float32)
    torch_input = torch.from_numpy(img).view(1,1,H,W)
    torch_kp = torch.from_numpy(keypoints)

    model = SuperPointDesc(align_corners=args.align_corners)
    load_weights(model, args.weights)
    model.eval()

    with torch.inference_mode():
        desc_torch = model(torch_input, torch_kp).cpu().numpy().reshape(256, -1)

    session = ort.InferenceSession(args.onnx, providers=['CPUExecutionProvider'])
    ort_inputs = {
        'input': img.reshape(1,1,H,W).astype(np.float32),
        'keypoints': keypoints.astype(np.float32)
    }
    ort_out = session.run(None, ort_inputs)[0].reshape(256, -1)

    # If onnx not normalized (safety), normalize
    ort_out = ort_out / (np.linalg.norm(ort_out, axis=0, keepdims=True) + 1e-8)

    assert desc_torch.shape == ort_out.shape
    abs_diff = np.abs(desc_torch - ort_out)
    cos_d = cosine_diff(desc_torch, ort_out)

    print(f'Image: {args.image}, size={H}x{W}, points={pts.shape[0]}')
    print(f'max_abs_diff={abs_diff.max():.6f}, mean_abs_diff={abs_diff.mean():.6f}')
    print(f'max_cos_diff={cos_d.max():.6f}, mean_cos_diff={cos_d.mean():.6f}')

    worst_idx = np.argmax(cos_d)
    print(f'worst point index={worst_idx}, coord=({pts[worst_idx,0]:.2f},{pts[worst_idx,1]:.2f}), cos_diff={cos_d[worst_idx]:.6f}')

    if abs_diff.max() < 1e-3 and cos_d.max() < 1e-3:
        print('PASS: ONNX matches PyTorch within 1e-3 thresholds')
    else:
        print('FAIL: mismatch exceeds thresholds')

    if args.dump_prefix:
        out_dir = Path(args.dump_prefix).parent
        out_dir.mkdir(parents=True, exist_ok=True)
        desc_path = Path(f"{args.dump_prefix}_desc.bin")
        kp_path = Path(f"{args.dump_prefix}_kp.bin")
        # desc: shape (256, N) float32
        desc_torch.astype(np.float32).tofile(desc_path)
        # kp: shape (N,2) float32
        pts.astype(np.float32).tofile(kp_path)
        print(f"Saved baseline desc to {desc_path}, keypoints to {kp_path}")


if __name__ == '__main__':
    main()
