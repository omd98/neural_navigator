"""
Standalone script to plot training loss curves from training_history.json.
Uses PIL for basic plotting when matplotlib has compatibility issues.
"""

import json
import argparse
from pathlib import Path

def plot_with_matplotlib(train_losses, val_losses, save_path):
    """Try plotting with matplotlib."""
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt

        plt.figure(figsize=(10, 6))
        epochs = range(1, len(train_losses) + 1)

        plt.plot(epochs, train_losses, 'b-', label='Training Loss', linewidth=2)
        plt.plot(epochs, val_losses, 'r-', label='Validation Loss', linewidth=2)

        plt.xlabel('Epoch', fontsize=12)
        plt.ylabel('MSE Loss', fontsize=12)
        plt.title('Neural Navigator Training Progress', fontsize=14)
        plt.legend(fontsize=10)
        plt.grid(True, alpha=0.3)

        min_train_idx = train_losses.index(min(train_losses))
        min_val_idx = val_losses.index(min(val_losses))
        plt.annotate(f'Min: {min(train_losses):.4f}',
                     xy=(min_train_idx + 1, min(train_losses)), fontsize=9)
        plt.annotate(f'Min: {min(val_losses):.4f}',
                     xy=(min_val_idx + 1, min(val_losses)), fontsize=9)

        plt.tight_layout()
        plt.savefig(save_path, dpi=150)
        plt.close()
        return True
    except Exception as e:
        print(f"Matplotlib failed: {e}")
        return False


def plot_with_pil(train_losses, val_losses, save_path):
    """Plot using PIL as fallback."""
    from PIL import Image, ImageDraw, ImageFont

    # Canvas dimensions
    width, height = 800, 500
    margin = 60
    plot_width = width - 2 * margin
    plot_height = height - 2 * margin

    # Create image
    img = Image.new('RGB', (width, height), 'white')
    draw = ImageDraw.Draw(img)

    # Calculate scales
    max_loss = max(max(train_losses), max(val_losses)) * 1.1
    min_loss = 0
    num_epochs = len(train_losses)

    def to_pixel(epoch, loss):
        x = margin + (epoch - 1) / (num_epochs - 1) * plot_width
        y = margin + (1 - (loss - min_loss) / (max_loss - min_loss)) * plot_height
        return int(x), int(y)

    # Draw grid
    for i in range(5):
        y = margin + i * plot_height / 4
        draw.line([(margin, y), (width - margin, y)], fill='lightgray', width=1)
        loss_val = max_loss - i * (max_loss - min_loss) / 4
        draw.text((5, y - 8), f'{loss_val:.3f}', fill='black')

    # Draw axes
    draw.line([(margin, margin), (margin, height - margin)], fill='black', width=2)
    draw.line([(margin, height - margin), (width - margin, height - margin)], fill='black', width=2)

    # Plot training loss (blue)
    train_points = [to_pixel(i + 1, loss) for i, loss in enumerate(train_losses)]
    for i in range(len(train_points) - 1):
        draw.line([train_points[i], train_points[i + 1]], fill='blue', width=2)

    # Plot validation loss (red)
    val_points = [to_pixel(i + 1, loss) for i, loss in enumerate(val_losses)]
    for i in range(len(val_points) - 1):
        draw.line([val_points[i], val_points[i + 1]], fill='red', width=2)

    # Labels
    draw.text((width // 2 - 100, 10), 'Neural Navigator Training Progress', fill='black')
    draw.text((width // 2 - 30, height - 25), 'Epoch', fill='black')

    # Legend
    draw.rectangle([(width - 150, 20), (width - 20, 70)], outline='black')
    draw.line([(width - 140, 35), (width - 110, 35)], fill='blue', width=2)
    draw.text((width - 105, 28), 'Train', fill='black')
    draw.line([(width - 140, 55), (width - 110, 55)], fill='red', width=2)
    draw.text((width - 105, 48), 'Val', fill='black')

    # Min values annotation
    min_train = min(train_losses)
    min_val = min(val_losses)
    draw.text((margin + 10, margin + 10),
              f'Min Train: {min_train:.4f}, Min Val: {min_val:.4f}', fill='darkgreen')

    img.save(save_path)
    return True


def main():
    parser = argparse.ArgumentParser(description='Plot training loss curves')
    parser.add_argument('--history', type=str, default='outputs/training_history.json',
                        help='Path to training history JSON')
    parser.add_argument('--output', type=str, default='outputs/training_loss_curves.png',
                        help='Output image path')
    args = parser.parse_args()

    # Load history
    with open(args.history, 'r') as f:
        history = json.load(f)

    train_losses = history['train_losses']
    val_losses = history['val_losses']

    print(f"Loaded {len(train_losses)} epochs of training data")
    print(f"Best validation loss: {history['best_val_loss']:.6f}")

    # Try matplotlib first, fall back to PIL
    if not plot_with_matplotlib(train_losses, val_losses, args.output):
        print("Using PIL fallback for plotting...")
        plot_with_pil(train_losses, val_losses, args.output)

    print(f"Loss curves saved to {args.output}")


if __name__ == '__main__':
    main()
