"""Run BlindPSNR inference on a set of enhanced candidates.

Given a low-light image and multiple enhanced candidates, predict the PSNR
of each candidate and select the best one.

Usage:
    python scripts/predict.py \
        --low_image path/to/low_light.jpg \
        --candidates path/to/candidate1.jpg path/to/candidate2.jpg ... \
        --model_ckpt checkpoints/best_student.pth
"""

import os
import sys
import argparse

import torch
from PIL import Image
from torchvision import transforms

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.model import DLESModel


def main():
    parser = argparse.ArgumentParser(
        description='BlindPSNR: No-reference PSNR prediction for LLIE candidate selection')
    parser.add_argument('--low_image', type=str, required=True,
                        help='Path to the low-light input image')
    parser.add_argument('--candidates', type=str, nargs='+', required=True,
                        help='Paths to enhanced candidate images')
    parser.add_argument('--model_ckpt', type=str, required=True,
                        help='Path to the trained student checkpoint')
    parser.add_argument('--device', type=str, default='cuda:0')
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')

    model = DLESModel(is_teacher=False, pretrained=False).to(device)
    model.load_state_dict(torch.load(args.model_ckpt, map_location=device))
    model.eval()

    to_tensor = transforms.ToTensor()

    low = to_tensor(Image.open(args.low_image).convert('RGB')).unsqueeze(0).to(device)

    results = []
    with torch.no_grad():
        for cand_path in args.candidates:
            enhanced = to_tensor(Image.open(cand_path).convert('RGB')).unsqueeze(0).to(device)

            if enhanced.shape[2:] != low.shape[2:]:
                enhanced = torch.nn.functional.interpolate(
                    enhanced, size=low.shape[2:], mode='bilinear', align_corners=False)

            psnr, sigma, ranking = model.predict_psnr(enhanced, low)
            results.append({
                'path': cand_path,
                'predicted_psnr': psnr.item(),
                'uncertainty': sigma.item(),
            })

    results.sort(key=lambda x: x['predicted_psnr'], reverse=True)

    print(f"\n{'Rank':<6} {'Predicted PSNR':>15} {'Uncertainty':>12}   Path")
    print("-" * 70)
    for i, r in enumerate(results):
        marker = " <-- best" if i == 0 else ""
        print(f"{i+1:<6} {r['predicted_psnr']:>15.2f} {r['uncertainty']:>12.2f}   "
              f"{os.path.basename(r['path'])}{marker}")


if __name__ == '__main__':
    main()
