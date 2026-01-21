"""
Training script for Neural Navigator model.
Implements training loop with MSE loss and loss curve logging.
"""

import os
import argparse
import json
from pathlib import Path
from datetime import datetime

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR

from data_loader import create_dataloaders, get_vocab_size
from model import create_model


def try_import_matplotlib():
    """Try to import matplotlib, return None if unavailable."""
    try:
        import matplotlib
        matplotlib.use('Agg')  # Non-interactive backend
        import matplotlib.pyplot as plt
        return plt
    except (ImportError, AttributeError):
        return None


def train_epoch(
    model: nn.Module,
    train_loader,
    criterion: nn.Module,
    optimizer: optim.Optimizer,
    device: torch.device,
    epoch: int
) -> float:
    """Train for one epoch."""
    model.train()
    total_loss = 0.0
    num_batches = 0

    for batch_idx, batch in enumerate(train_loader):
        # Move to device
        images = batch['image'].to(device)
        text_tokens = batch['text_tokens'].to(device)
        target_path = batch['path'].to(device)

        # Forward pass
        optimizer.zero_grad()
        pred_path = model(images, text_tokens)

        # Compute loss
        loss = criterion(pred_path, target_path)

        # Backward pass
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        total_loss += loss.item()
        num_batches += 1

        if batch_idx % 10 == 0:
            print(f"  Batch {batch_idx}/{len(train_loader)}, Loss: {loss.item():.6f}")

    return total_loss / num_batches


def validate(
    model: nn.Module,
    val_loader,
    criterion: nn.Module,
    device: torch.device
) -> float:
    """Validate the model."""
    model.eval()
    total_loss = 0.0
    num_batches = 0

    with torch.no_grad():
        for batch in val_loader:
            images = batch['image'].to(device)
            text_tokens = batch['text_tokens'].to(device)
            target_path = batch['path'].to(device)

            pred_path = model(images, text_tokens)
            loss = criterion(pred_path, target_path)

            total_loss += loss.item()
            num_batches += 1

    return total_loss / num_batches


def plot_loss_curves(
    train_losses: list,
    val_losses: list,
    save_path: str
):
    """Plot and save training/validation loss curves."""
    plt = try_import_matplotlib()
    if plt is None:
        print("Warning: matplotlib not available, skipping loss curve plot")
        print("Loss data saved to training_history.json for manual plotting")
        return

    plt.figure(figsize=(10, 6))
    epochs = range(1, len(train_losses) + 1)

    plt.plot(epochs, train_losses, 'b-', label='Training Loss', linewidth=2)
    plt.plot(epochs, val_losses, 'r-', label='Validation Loss', linewidth=2)

    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('MSE Loss', fontsize=12)
    plt.title('Neural Navigator Training Progress', fontsize=14)
    plt.legend(fontsize=10)
    plt.grid(True, alpha=0.3)

    # Add min loss annotations
    min_train_idx = train_losses.index(min(train_losses))
    min_val_idx = val_losses.index(min(val_losses))
    plt.annotate(f'Min: {min(train_losses):.4f}',
                 xy=(min_train_idx + 1, min(train_losses)),
                 fontsize=9)
    plt.annotate(f'Min: {min(val_losses):.4f}',
                 xy=(min_val_idx + 1, min(val_losses)),
                 fontsize=9)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Loss curves saved to {save_path}")


def main():
    parser = argparse.ArgumentParser(description='Train Neural Navigator')
    parser.add_argument('--train_dir', type=str,
                        default='assignment_dataset/data',
                        help='Path to training data')
    parser.add_argument('--test_dir', type=str,
                        default='assignment_dataset/test_data',
                        help='Path to test data')
    parser.add_argument('--output_dir', type=str,
                        default='outputs',
                        help='Directory for outputs')
    parser.add_argument('--epochs', type=int, default=50,
                        help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=32,
                        help='Batch size')
    parser.add_argument('--lr', type=float, default=1e-3,
                        help='Learning rate')
    parser.add_argument('--embed_dim', type=int, default=256,
                        help='Embedding dimension')
    parser.add_argument('--num_layers', type=int, default=4,
                        help='Number of decoder layers')
    parser.add_argument('--num_heads', type=int, default=8,
                        help='Number of attention heads')
    parser.add_argument('--dropout', type=float, default=0.1,
                        help='Dropout rate')
    parser.add_argument('--device', type=str, default='auto',
                        help='Device (cuda/cpu/auto)')
    parser.add_argument('--num_workers', type=int, default=4,
                        help='DataLoader workers')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed')
    args = parser.parse_args()

    # Set random seed
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    # Determine device
    if args.device == 'auto':
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        device = torch.device(args.device)
    print(f"Using device: {device}")

    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Create dataloaders
    print("\nLoading data...")
    train_loader, val_loader, _ = create_dataloaders(
        args.train_dir,
        args.test_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers
    )
    print(f"Training batches: {len(train_loader)}")
    print(f"Validation batches: {len(val_loader)}")

    # Create model
    vocab_size = get_vocab_size()
    model = create_model(
        vocab_size=vocab_size,
        embed_dim=args.embed_dim,
        num_decoder_layers=args.num_layers,
        num_heads=args.num_heads,
        dropout=args.dropout
    ).to(device)
    print(f"\nModel created with {model.count_parameters():,} parameters")

    # Loss and optimizer
    criterion = nn.MSELoss()
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)

    # Training history
    train_losses = []
    val_losses = []
    best_val_loss = float('inf')

    print(f"\nStarting training for {args.epochs} epochs...")
    print("=" * 60)

    for epoch in range(1, args.epochs + 1):
        print(f"\nEpoch {epoch}/{args.epochs}")
        print("-" * 40)

        # Train
        train_loss = train_epoch(model, train_loader, criterion, optimizer, device, epoch)
        train_losses.append(train_loss)

        # Validate
        val_loss = validate(model, val_loader, criterion, device)
        val_losses.append(val_loss)

        # Update scheduler
        scheduler.step()
        current_lr = scheduler.get_last_lr()[0]

        print(f"Train Loss: {train_loss:.6f}, Val Loss: {val_loss:.6f}, LR: {current_lr:.2e}")

        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            checkpoint_path = output_dir / 'best_model.pt'
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'train_loss': train_loss,
                'val_loss': val_loss,
                'config': {
                    'vocab_size': vocab_size,
                    'embed_dim': args.embed_dim,
                    'num_layers': args.num_layers,
                    'num_heads': args.num_heads,
                    'dropout': args.dropout
                }
            }, checkpoint_path)
            print(f"  -> New best model saved! (val_loss: {val_loss:.6f})")

        # Save periodic checkpoint
        if epoch % 10 == 0:
            checkpoint_path = output_dir / f'checkpoint_epoch_{epoch}.pt'
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'train_loss': train_loss,
                'val_loss': val_loss
            }, checkpoint_path)

    print("\n" + "=" * 60)
    print("Training complete!")
    print(f"Best validation loss: {best_val_loss:.6f}")

    # Plot and save loss curves
    plot_loss_curves(
        train_losses,
        val_losses,
        str(output_dir / 'training_loss_curves.png')
    )

    # Save training history
    history = {
        'train_losses': train_losses,
        'val_losses': val_losses,
        'best_val_loss': best_val_loss,
        'config': vars(args)
    }
    with open(output_dir / 'training_history.json', 'w') as f:
        json.dump(history, f, indent=2)

    print(f"\nAll outputs saved to {output_dir}/")


if __name__ == '__main__':
    main()
