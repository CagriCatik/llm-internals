"""
Clean PyTorch GPU training script.

Covers:
1. Check PyTorch and CUDA
2. Select CPU or CUDA device
3. Demonstrate tensor movement between devices
4. Create toy train/test data
5. Build Dataset and DataLoader objects
6. Define a small neural network
7. Train on the selected device
8. Evaluate accuracy on train and test data
"""

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader


# ============================================================
# 1. Environment and device setup
# ============================================================

def print_environment_info() -> None:
    """Print PyTorch version and CUDA availability."""
    print("PyTorch version:", torch.__version__)
    print("CUDA available:", torch.cuda.is_available())

    if torch.cuda.is_available():
        print("CUDA version used by PyTorch:", torch.version.cuda)
        print("GPU device:", torch.cuda.get_device_name(0))


def get_device() -> torch.device:
    """Return CUDA device if available, otherwise CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ============================================================
# 2. Tensor device demonstration
# ============================================================

def demonstrate_device_tensors(device: torch.device) -> None:
    """Show how tensor operations work on CPU or CUDA."""
    print("\n--- Tensor device demonstration ---")

    tensor_1 = torch.tensor([1.0, 2.0, 3.0])
    tensor_2 = torch.tensor([4.0, 5.0, 6.0])

    print("CPU tensor result:", tensor_1 + tensor_2)

    tensor_1 = tensor_1.to(device)
    tensor_2 = tensor_2.to(device)

    print(f"{device} tensor result:", tensor_1 + tensor_2)

    tensor_1_cpu = tensor_1.to("cpu")
    tensor_2_cpu = tensor_2.to("cpu")

    print("Moved back to CPU:", tensor_1_cpu + tensor_2_cpu)


# ============================================================
# 3. Toy data
# ============================================================

def create_toy_data() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Create small training and test tensors."""
    x_train = torch.tensor([
        [-1.2, 3.1],
        [-0.9, 2.9],
        [-0.5, 2.6],
        [2.3, -1.1],
        [2.7, -1.5],
    ])

    y_train = torch.tensor([0, 0, 0, 1, 1])

    x_test = torch.tensor([
        [-0.8, 2.8],
        [2.6, -1.6],
    ])

    y_test = torch.tensor([0, 1])

    return x_train, y_train, x_test, y_test


# ============================================================
# 4. Dataset and DataLoader
# ============================================================

class ToyDataset(Dataset):
    """Dataset wrapper for toy classification data."""

    def __init__(self, features: torch.Tensor, labels: torch.Tensor) -> None:
        self.features = features
        self.labels = labels

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.features[index], self.labels[index]

    def __len__(self) -> int:
        return self.labels.shape[0]


def create_data_loaders(
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    x_test: torch.Tensor,
    y_test: torch.Tensor,
    batch_size: int = 2,
) -> tuple[DataLoader, DataLoader]:
    """Create train and test dataloaders."""
    train_dataset = ToyDataset(x_train, y_train)
    test_dataset = ToyDataset(x_test, y_test)

    train_loader = DataLoader(
        dataset=train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        drop_last=True,
    )

    test_loader = DataLoader(
        dataset=test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )

    return train_loader, test_loader


# ============================================================
# 5. Neural network
# ============================================================

class NeuralNetwork(torch.nn.Module):
    """Small feed-forward neural network."""

    def __init__(self, num_inputs: int, num_outputs: int) -> None:
        super().__init__()

        self.layers = torch.nn.Sequential(
            torch.nn.Linear(num_inputs, 30),
            torch.nn.ReLU(),

            torch.nn.Linear(30, 20),
            torch.nn.ReLU(),

            torch.nn.Linear(20, num_outputs),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return raw model logits."""
        return self.layers(x)


def create_model(device: torch.device) -> NeuralNetwork:
    """Create model and move it to the selected device."""
    model = NeuralNetwork(num_inputs=2, num_outputs=2)
    model.to(device)
    return model


# ============================================================
# 6. Training
# ============================================================

def train_model(
    model: NeuralNetwork,
    train_loader: DataLoader,
    device: torch.device,
    num_epochs: int = 3,
    learning_rate: float = 0.5,
) -> None:
    """Train the model on CPU or GPU."""
    optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate)

    print("\n--- Training ---")

    for epoch in range(num_epochs):
        model.train()

        for batch_index, (features, labels) in enumerate(train_loader, start=1):
            features = features.to(device)
            labels = labels.to(device)

            logits = model(features)
            loss = F.cross_entropy(logits, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            print(
                f"Epoch {epoch + 1:03d}/{num_epochs:03d}"
                f" | Batch {batch_index:03d}/{len(train_loader):03d}"
                f" | Loss: {loss.item():.2f}"
            )


# ============================================================
# 7. Evaluation
# ============================================================

def compute_accuracy(
    model: NeuralNetwork,
    dataloader: DataLoader,
    device: torch.device,
) -> float:
    """Compute classification accuracy."""
    model.eval()

    correct = 0
    total_examples = 0

    for features, labels in dataloader:
        features = features.to(device)
        labels = labels.to(device)

        with torch.no_grad():
            logits = model(features)

        predictions = torch.argmax(logits, dim=1)

        correct += torch.sum(predictions == labels).item()
        total_examples += labels.shape[0]

    return correct / total_examples


def evaluate_model(
    model: NeuralNetwork,
    train_loader: DataLoader,
    test_loader: DataLoader,
    device: torch.device,
) -> None:
    """Print train and test accuracy."""
    train_accuracy = compute_accuracy(model, train_loader, device)
    test_accuracy = compute_accuracy(model, test_loader, device)

    print("\n--- Evaluation ---")
    print(f"Train accuracy: {train_accuracy:.2f}")
    print(f"Test accuracy: {test_accuracy:.2f}")


# ============================================================
# 8. Main script
# ============================================================

def main() -> None:
    """Run the GPU-aware PyTorch training workflow."""
    torch.manual_seed(123)

    print_environment_info()

    device = get_device()
    print("Selected device:", device)

    demonstrate_device_tensors(device)

    x_train, y_train, x_test, y_test = create_toy_data()

    train_loader, test_loader = create_data_loaders(
        x_train=x_train,
        y_train=y_train,
        x_test=x_test,
        y_test=y_test,
        batch_size=2,
    )

    model = create_model(device)

    train_model(
        model=model,
        train_loader=train_loader,
        device=device,
        num_epochs=3,
        learning_rate=0.5,
    )

    evaluate_model(
        model=model,
        train_loader=train_loader,
        test_loader=test_loader,
        device=device,
    )


if __name__ == "__main__":
    main()