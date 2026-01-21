"""
Data Loader for Neural Navigator Dataset
Handles loading and preprocessing of images, text commands, and path annotations.
"""

import os
import json
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import torchvision.transforms as transforms


class NeuralNavigatorDataset(Dataset):
    """
    Dataset for Neural Navigator: loads map images, text commands, and path coordinates.

    Args:
        data_dir: Path to data directory (contains 'images' and 'annotations' subdirs)
        transform: Optional torchvision transforms for images
        is_test: If True, doesn't expect 'path' in annotations
    """

    # Vocabulary for text encoding
    VOCAB = {
        '<PAD>': 0, '<UNK>': 1,
        'go': 2, 'to': 3, 'the': 4,
        'red': 5, 'blue': 6, 'green': 7,
        'circle': 8, 'triangle': 9, 'square': 10,
        'navigate': 11, 'move': 12, 'head': 13, 'towards': 14
    }

    MAX_TEXT_LEN = 10
    PATH_LEN = 10
    IMG_SIZE = 128

    def __init__(
        self,
        data_dir: str,
        transform: Optional[transforms.Compose] = None,
        is_test: bool = False
    ):
        self.data_dir = Path(data_dir)
        self.images_dir = self.data_dir / 'images'
        self.annotations_dir = self.data_dir / 'annotations'
        self.is_test = is_test

        # Default transform: convert to tensor and normalize
        if transform is None:
            self.transform = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                     std=[0.229, 0.224, 0.225])
            ])
        else:
            self.transform = transform

        # Load all annotation files
        self.annotations = self._load_annotations()

    def _load_annotations(self) -> List[Dict]:
        """Load all JSON annotation files."""
        annotations = []
        annotation_files = sorted(self.annotations_dir.glob('*.json'))

        for ann_file in annotation_files:
            with open(ann_file, 'r') as f:
                ann = json.load(f)
                annotations.append(ann)

        return annotations

    def _tokenize_text(self, text: str) -> torch.Tensor:
        """Convert text command to token indices."""
        # Simple tokenization: lowercase and split
        tokens = text.lower().replace(',', '').replace('.', '').split()

        # Convert to indices
        indices = []
        for token in tokens[:self.MAX_TEXT_LEN]:
            idx = self.VOCAB.get(token, self.VOCAB['<UNK>'])
            indices.append(idx)

        # Pad to fixed length
        while len(indices) < self.MAX_TEXT_LEN:
            indices.append(self.VOCAB['<PAD>'])

        return torch.tensor(indices, dtype=torch.long)

    def _normalize_path(self, path: List[List[float]]) -> torch.Tensor:
        """Normalize path coordinates to [0, 1] range."""
        path_tensor = torch.tensor(path, dtype=torch.float32)
        # Normalize by image size
        path_tensor = path_tensor / self.IMG_SIZE
        return path_tensor

    def __len__(self) -> int:
        return len(self.annotations)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        ann = self.annotations[idx]

        # Load image
        img_path = self.images_dir / ann['image_file']
        image = Image.open(img_path).convert('RGB')
        image = self.transform(image)

        # Tokenize text
        text_tokens = self._tokenize_text(ann['text'])

        result = {
            'image': image,
            'text_tokens': text_tokens,
            'text_raw': ann['text'],
            'idx': idx
        }

        # Add path for training data
        if not self.is_test and 'path' in ann:
            path = self._normalize_path(ann['path'])
            result['path'] = path

            # Also include target position (normalized)
            if 'target' in ann and 'position' in ann['target']:
                target_pos = torch.tensor(ann['target']['position'], dtype=torch.float32)
                result['target_position'] = target_pos / self.IMG_SIZE

        return result


def create_dataloaders(
    train_dir: str,
    test_dir: str,
    batch_size: int = 32,
    num_workers: int = 4,
    val_split: float = 0.1
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Create training, validation, and test dataloaders.

    Args:
        train_dir: Path to training data directory
        test_dir: Path to test data directory
        batch_size: Batch size for dataloaders
        num_workers: Number of workers for data loading
        val_split: Fraction of training data to use for validation

    Returns:
        Tuple of (train_loader, val_loader, test_loader)
    """
    # Create full training dataset
    full_train_dataset = NeuralNavigatorDataset(train_dir, is_test=False)

    # Split into train and validation
    total_size = len(full_train_dataset)
    val_size = int(total_size * val_split)
    train_size = total_size - val_size

    train_dataset, val_dataset = torch.utils.data.random_split(
        full_train_dataset,
        [train_size, val_size],
        generator=torch.Generator().manual_seed(42)
    )

    # Create test dataset
    test_dataset = NeuralNavigatorDataset(test_dir, is_test=True)

    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=1,  # Process one at a time for inference
        shuffle=False,
        num_workers=num_workers
    )

    return train_loader, val_loader, test_loader


def get_vocab_size() -> int:
    """Return the vocabulary size for text embedding."""
    return len(NeuralNavigatorDataset.VOCAB)


if __name__ == '__main__':
    # Test the data loader
    import argparse

    parser = argparse.ArgumentParser(description='Test data loader')
    parser.add_argument('--data_dir', type=str,
                        default='assignment_dataset/data',
                        help='Path to training data directory')
    args = parser.parse_args()

    # Create dataset
    dataset = NeuralNavigatorDataset(args.data_dir)
    print(f"Dataset size: {len(dataset)}")

    # Get a sample
    sample = dataset[0]
    print(f"\nSample keys: {sample.keys()}")
    print(f"Image shape: {sample['image'].shape}")
    print(f"Text tokens shape: {sample['text_tokens'].shape}")
    print(f"Text raw: {sample['text_raw']}")
    print(f"Path shape: {sample['path'].shape}")
    print(f"Path (first 3 points): {sample['path'][:3]}")

    # Test dataloader
    print("\n--- Testing DataLoader ---")
    train_loader, val_loader, test_loader = create_dataloaders(
        args.data_dir,
        args.data_dir.replace('data', 'test_data'),
        batch_size=4,
        num_workers=0
    )

    batch = next(iter(train_loader))
    print(f"Batch image shape: {batch['image'].shape}")
    print(f"Batch text_tokens shape: {batch['text_tokens'].shape}")
    print(f"Batch path shape: {batch['path'].shape}")
