"""Run BlindPSNR inference on a set of enhanced candidates.

Supports both:
  - v2.0 brightness-conditioned checkpoints (default, IEEE SPL revision):
      predicts content error R_hat(L, E) and combines with analytic B(mu_E, t)
      for a scalar deployment target (--target 0.5) or RGB target (--target r g b).
  - v1.0 unconditioned checkpoints (initial submission archive):
      automatically detected from checkpoint keys.

Usage:
    python scripts/predict.py \
        --low_image path/to/low_light.jpg \
        --candidates path/to/cand1.jpg path/to/cand2.jpg ... \
        --model_ckpt checkpoints/blindpsnr_r1_seed42.pth \
        --target 0.5
"""

import argparse
import os
import sys

import numpy as np
import torch
from PIL import Image
from torchvision import transforms

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.brightness import b_rgb, b_scalar, compute_image_means, conditioned_psnr
from src.model import DLESModel, build_blindpsnr


def load_resized_tensor(path, size, to_tensor):
    img = Image.open(path).convert('RGB')
    if size is not None:
        img = img.resize((size, size), Image.BILINEAR)
    return to_tensor(img).unsqueeze(0)


def main():
    parser = argparse.ArgumentParser(
        description='BlindPSNR: Brightness-conditioned no-reference PSNR prediction')
    parser.add_argument('--low_image', type=str, required=True,
                        help='Path to the low-light input image')
    parser.add_argument('--candidates', type=str, nargs='+', required=True,
                        help='Paths to enhanced candidate images')
    parser.add_argument('--model_ckpt', type=str, required=True,
                        help='Path to a v2.0 or v1.0 BlindPSNR checkpoint')
    parser.add_argument('--target', type=float, nargs='+', default=[0.5],
                        help='Target brightness in [0, 1]: 1 scalar (default: 0.5) or 3 RGB means')
    parser.add_argument('--eval_size', type=int, default=384,
                        help='Resize resolution for v2.0 content-error prediction (default: 384)')
    parser.add_argument('--device', type=str, default='cuda:0')
    args = parser.parse_args()

    if len(args.target) not in (1, 3):
        parser.error('--target expects either 1 scalar (e.g. 0.5) or 3 RGB values (e.g. 0.45 0.44 0.42)')

    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    state = torch.load(args.model_ckpt, map_location=device, weights_only=True)
    is_conditional = any(k.startswith('base.') for k in state.keys())

    if is_conditional:
        model = build_blindpsnr(pretrained=False, brightness_conditioned=True).to(device)
    else:
        model = DLESModel(is_teacher=False, pretrained=False).to(device)
    model.load_state_dict(state, strict=True)
    model.eval()

    to_tensor = transforms.ToTensor()
    low = load_resized_tensor(
        args.low_image, args.eval_size if is_conditional else None, to_tensor
    ).to(device)

    results = []
    with torch.no_grad():
        for cand_path in args.candidates:
            enhanced = load_resized_tensor(
                cand_path, args.eval_size if is_conditional else None, to_tensor
            ).to(device)
            if enhanced.shape[2:] != low.shape[2:]:
                enhanced = torch.nn.functional.interpolate(
                    enhanced, size=low.shape[2:], mode='bilinear', align_corners=False
                )

            if is_conditional:
                log_r, r_hat, sigma = model.predict_content_error(enhanced, low)
                mu_e = compute_image_means(cand_path)
                if len(args.target) == 1:
                    b_val = float(b_scalar(mu_e, args.target[0]))
                else:
                    b_val = float(b_rgb(mu_e, np.array(args.target, dtype=np.float64)))
                psnr_val = float(conditioned_psnr(log_r.item(), b_val))
                results.append({
                    'path': cand_path,
                    'predicted_psnr': psnr_val,
                    'b_term': b_val,
                    'r_hat': float(r_hat.item()),
                    'uncertainty': float(sigma.item()),
                })
            else:
                psnr, sigma, _ = model.predict_psnr(enhanced, low)
                results.append({
                    'path': cand_path,
                    'predicted_psnr': float(psnr.item()),
                    'b_term': None,
                    'r_hat': None,
                    'uncertainty': float(sigma.item()),
                })

    results.sort(key=lambda x: x['predicted_psnr'], reverse=True)

    if is_conditional:
        target_str = f'{args.target[0]:.3f}' if len(args.target) == 1 else str(args.target)
        print(f"\nBlindPSNR v2.0 (target brightness t = {target_str})")
        print(f"{'Rank':<6} {'Pred PSNR (dB)':>15} {'B(mu_E,t)':>12} {'R_hat':>12}   Path")
        print('-' * 76)
        for i, r in enumerate(results):
            marker = ' <-- best' if i == 0 else ''
            print(
                f"{i+1:<6} {r['predicted_psnr']:>15.2f} {r['b_term']:>12.5f} "
                f"{r['r_hat']:>12.5f}   {os.path.basename(r['path'])}{marker}"
            )
    else:
        print(f"\nBlindPSNR v1.0 (unconditioned)")
        print(f"{'Rank':<6} {'Predicted PSNR':>15} {'Uncertainty':>12}   Path")
        print('-' * 70)
        for i, r in enumerate(results):
            marker = ' <-- best' if i == 0 else ''
            print(
                f"{i+1:<6} {r['predicted_psnr']:>15.2f} {r['uncertainty']:>12.2f}   "
                f"{os.path.basename(r['path'])}{marker}"
            )


if __name__ == '__main__':
    main()
