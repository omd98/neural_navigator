"""
Prediction script for Neural Navigator.
Loads a trained model and generates path predictions with visualizations.
"""

import os
import argparse
from pathlib import Path

import torch
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torchvision.transforms as transforms

from data_loader import NeuralNavigatorDataset, get_vocab_size
from model import create_model


def load_model(checkpoint_path: str, device: torch.device):
    """Load trained model from checkpoint."""
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)

    # Get config
    config = checkpoint.get('config', {})
    vocab_size = config.get('vocab_size', get_vocab_size())
    embed_dim = config.get('embed_dim', 256)
    num_layers = config.get('num_layers', 4)
    num_heads = config.get('num_heads', 8)
    dropout = config.get('dropout', 0.1)

    # Create model
    model = create_model(
        vocab_size=vocab_size,
        embed_dim=embed_dim,
        num_decoder_layers=num_layers,
        num_heads=num_heads,
        dropout=dropout
    ).to(device)

    # Load weights
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    print(f"Model loaded from {checkpoint_path}")
    print(f"  Epoch: {checkpoint.get('epoch', 'N/A')}")
    print(f"  Val Loss: {checkpoint.get('val_loss', 'N/A'):.6f}" if checkpoint.get('val_loss') else "")

    return model


def visualize_path(
    image_path: str,
    predicted_path: np.ndarray,
    text_command: str,
    output_path: str,
    show_points: bool = True
):
    """
    Visualize predicted path on the image using PIL.

    Args:
        image_path: Path to the original image
        predicted_path: Predicted path coordinates (path_len, 2), in pixel space
        text_command: Text command used for prediction
        output_path: Where to save the visualization
        show_points: Whether to show individual path points
    """
    # Load original image and create canvas with title area
    orig_img = Image.open(image_path).convert('RGB')
    img_w, img_h = orig_img.size

    # Create larger canvas for title and legend
    canvas_h = img_h + 50  # Extra space for title
    canvas_w = img_w + 80  # Extra space for legend
    canvas = Image.new('RGB', (canvas_w, canvas_h), 'white')

    # Paste original image
    canvas.paste(orig_img, (0, 30))

    draw = ImageDraw.Draw(canvas)

    # Draw title
    title = f'Command: "{text_command}"'
    draw.text((5, 5), title, fill='black')

    # Draw path as connected line (offset by 30 for title)
    path_points = [(int(p[0]), int(p[1]) + 30) for p in predicted_path]

    # Draw line segments
    for i in range(len(path_points) - 1):
        draw.line([path_points[i], path_points[i+1]], fill='lime', width=2)

    # Draw points
    if show_points:
        for i, point in enumerate(path_points):
            if i == 0:
                color = 'blue'
                radius = 5
            elif i == len(path_points) - 1:
                color = 'red'
                radius = 6
            else:
                color = 'cyan'
                radius = 3

            draw.ellipse([
                point[0] - radius, point[1] - radius,
                point[0] + radius, point[1] + radius
            ], fill=color, outline='white')

    # Draw legend on the right side
    legend_x = img_w + 5
    legend_y = 40

    # Legend box
    draw.rectangle([(legend_x, legend_y), (canvas_w - 5, legend_y + 70)],
                   outline='gray', fill='white')

    # Start point
    draw.ellipse([legend_x + 5, legend_y + 8, legend_x + 15, legend_y + 18],
                 fill='blue', outline='white')
    draw.text((legend_x + 20, legend_y + 5), 'Start', fill='black')

    # End point
    draw.ellipse([legend_x + 5, legend_y + 28, legend_x + 15, legend_y + 38],
                 fill='red', outline='white')
    draw.text((legend_x + 20, legend_y + 25), 'Target', fill='black')

    # Path line
    draw.line([(legend_x + 5, legend_y + 53), (legend_x + 15, legend_y + 53)],
              fill='lime', width=2)
    draw.text((legend_x + 20, legend_y + 45), 'Path', fill='black')

    canvas.save(output_path)
    print(f"Visualization saved to {output_path}")


def predict_single(
    model,
    image_path: str,
    text_command: str,
    device: torch.device
) -> np.ndarray:
    """
    Make prediction for a single image and text command.

    Returns:
        Path coordinates in pixel space (path_len, 2)
    """
    # Prepare image
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])

    image = Image.open(image_path).convert('RGB')
    image_tensor = transform(image).unsqueeze(0).to(device)

    # Tokenize text
    dataset = NeuralNavigatorDataset.__new__(NeuralNavigatorDataset)
    text_tokens = dataset._tokenize_text(text_command).unsqueeze(0).to(device)

    # Predict
    with torch.no_grad():
        pred_path = model(image_tensor, text_tokens)

    # Convert to pixel coordinates
    pred_path = pred_path.squeeze(0).cpu().numpy()
    pred_path = pred_path * 128  # Denormalize to pixel space

    return pred_path


def predict_test_set(
    model,
    test_dir: str,
    output_dir: str,
    device: torch.device,
    num_samples: int = 10
):
    """Generate predictions for test set samples."""
    test_dataset = NeuralNavigatorDataset(test_dir, is_test=True)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Select samples
    indices = list(range(min(num_samples, len(test_dataset))))

    print(f"\nGenerating predictions for {len(indices)} test samples...")

    for idx in indices:
        sample = test_dataset[idx]

        # Get image path
        image_path = test_dataset.images_dir / test_dataset.annotations[idx]['image_file']

        # Predict
        image_tensor = sample['image'].unsqueeze(0).to(device)
        text_tokens = sample['text_tokens'].unsqueeze(0).to(device)

        with torch.no_grad():
            pred_path = model(image_tensor, text_tokens)

        pred_path = pred_path.squeeze(0).cpu().numpy() * 128

        # Visualize
        output_file = output_path / f'prediction_{idx:04d}.png'
        visualize_path(
            str(image_path),
            pred_path,
            sample['text_raw'],
            str(output_file)
        )

    print(f"\nAll predictions saved to {output_path}/")


def main():
    parser = argparse.ArgumentParser(description='Neural Navigator Prediction')
    parser.add_argument('--checkpoint', type=str, default='outputs/best_model.pt',
                        help='Path to model checkpoint')
    parser.add_argument('--test_dir', type=str, default='assignment_dataset/test_data',
                        help='Path to test data directory')
    parser.add_argument('--output_dir', type=str, default='predictions',
                        help='Output directory for visualizations')
    parser.add_argument('--image', type=str, default=None,
                        help='Single image path for prediction')
    parser.add_argument('--text', type=str, default=None,
                        help='Text command for single image prediction')
    parser.add_argument('--num_samples', type=int, default=10,
                        help='Number of test samples to process')
    parser.add_argument('--device', type=str, default='auto',
                        help='Device (cuda/cpu/auto)')
    args = parser.parse_args()

    # Determine device
    if args.device == 'auto':
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        device = torch.device(args.device)
    print(f"Using device: {device}")

    # Load model
    model = load_model(args.checkpoint, device)

    # Create output directory
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    if args.image and args.text:
        # Single prediction mode
        print(f"\nPredicting for: {args.image}")
        print(f"Command: {args.text}")

        pred_path = predict_single(model, args.image, args.text, device)

        output_file = Path(args.output_dir) / 'single_prediction.png'
        visualize_path(args.image, pred_path, args.text, str(output_file))

        print(f"\nPredicted path points:")
        for i, (x, y) in enumerate(pred_path):
            print(f"  {i}: ({x:.1f}, {y:.1f})")
    else:
        # Batch prediction mode
        predict_test_set(model, args.test_dir, args.output_dir, device, args.num_samples)


if __name__ == '__main__':
    main()
