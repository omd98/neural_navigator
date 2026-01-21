"""
Evaluation script for Neural Navigator.
Computes accuracy metrics on the validation set.
"""

import torch
import numpy as np
from pathlib import Path

from data_loader import create_dataloaders, get_vocab_size
from model import create_model


def evaluate_model(checkpoint_path: str, data_dir: str, test_dir: str):
    """Evaluate model on validation set and compute metrics."""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Load model
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    config = checkpoint.get('config', {})

    model = create_model(
        vocab_size=config.get('vocab_size', get_vocab_size()),
        embed_dim=config.get('embed_dim', 256),
        num_decoder_layers=config.get('num_layers', 4),
        num_heads=config.get('num_heads', 8),
        dropout=config.get('dropout', 0.1)
    ).to(device)

    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    # Create dataloaders
    _, val_loader, _ = create_dataloaders(data_dir, test_dir, batch_size=1, num_workers=0)

    total_mse = 0.0
    total_endpoint_error = 0.0
    total_samples = 0
    endpoint_within_10px = 0
    endpoint_within_5px = 0

    with torch.no_grad():
        for batch in val_loader:
            images = batch['image'].to(device)
            text_tokens = batch['text_tokens'].to(device)
            target_path = batch['path'].to(device)

            pred_path = model(images, text_tokens)

            # MSE (normalized coordinates)
            mse = ((pred_path - target_path) ** 2).mean().item()
            total_mse += mse

            # Endpoint error in pixels
            pred_endpoint = pred_path[0, -1] * 128  # Last point, denormalized
            target_endpoint = target_path[0, -1] * 128
            endpoint_error = torch.sqrt(((pred_endpoint - target_endpoint) ** 2).sum()).item()
            total_endpoint_error += endpoint_error

            if endpoint_error <= 10:
                endpoint_within_10px += 1
            if endpoint_error <= 5:
                endpoint_within_5px += 1

            total_samples += 1

    avg_mse = total_mse / total_samples
    avg_endpoint_error = total_endpoint_error / total_samples
    accuracy_10px = endpoint_within_10px / total_samples * 100
    accuracy_5px = endpoint_within_5px / total_samples * 100

    # Calculate relative error (as % of image size)
    relative_error = (avg_endpoint_error / 128) * 100

    print(f"\n{'='*50}")
    print("EVALUATION RESULTS (Validation Set)")
    print(f"{'='*50}")
    print(f"Total samples: {total_samples}")
    print(f"\nPath Metrics:")
    print(f"  Average MSE (normalized): {avg_mse:.6f}")
    print(f"  RMSE (pixels): {np.sqrt(avg_mse) * 128:.2f}")
    print(f"\nEndpoint Accuracy:")
    print(f"  Average endpoint error: {avg_endpoint_error:.2f} pixels")
    print(f"  Relative error: {relative_error:.1f}% of image size")
    print(f"  Accuracy (within 10px): {accuracy_10px:.1f}%")
    print(f"  Accuracy (within 5px): {accuracy_5px:.1f}%")
    print(f"{'='*50}\n")

    return {
        'avg_mse': avg_mse,
        'avg_endpoint_error_px': avg_endpoint_error,
        'relative_error_pct': relative_error,
        'accuracy_10px': accuracy_10px,
        'accuracy_5px': accuracy_5px,
        'total_samples': total_samples
    }


if __name__ == '__main__':
    results = evaluate_model(
        'outputs/best_model.pt',
        'assignment_dataset/data',
        'assignment_dataset/test_data'
    )
