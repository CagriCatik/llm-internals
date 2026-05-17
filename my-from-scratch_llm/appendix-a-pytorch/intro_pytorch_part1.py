"""
Clean PyTorch introduction script.

Covers:
1. Check PyTorch setup
2. Create tensors
3. Use common tensor operations
4. Build a simple computation graph
5. Use automatic differentiation
6. Define a neural network
7. Build datasets and dataloaders
8. Train the model
9. Evaluate accuracy
10. Save and reload model weights
"""

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader


# ============================================================
# 1. Environment check
# ============================================================

def print_environment_info() -> None:
    """Print PyTorch version and CUDA availability."""
    print("PyTorch version:", torch.__version__)
    print("CUDA available:", torch.cuda.is_available())


# ============================================================
# 2. Tensor basics
# ============================================================

def demonstrate_tensor_creation() -> None:
    """Create scalar, vector, matrix, and 3D tensors."""
    
    tensor_0d = torch.tensor(1)                                    # Scalar
    tensor_1d = torch.tensor([1, 2, 3])                            # Vector
    tensor_2d = torch.tensor([[1, 2],[3, 4],])                     # Matrix
    tensor_3d = torch.tensor([[[1, 2], [3, 4]],[[5, 6], [7, 8]],]) # 3D tensor

    print("\n--- Tensor creation ---")
    print("0D tensor:", tensor_0d)
    print("1D tensor:", tensor_1d)
    print("2D tensor:\n", tensor_2d)
    print("3D tensor:\n", tensor_3d)

def demonstrate_numpy_memory_sharing() -> None:
    """Show the difference between copying and sharing NumPy memory."""
    array_3d = np.array([
        [[1, 2], [3, 4]],
        [[5, 6], [7, 8]],
    ])

    copied_tensor = torch.tensor(array_3d)
    shared_tensor = torch.from_numpy(array_3d)

    array_3d[0, 0, 0] = 999

    print("\n--- NumPy memory sharing ---")
    print("Copied tensor remains unchanged:\n", copied_tensor)
    print("Shared tensor changes:\n", shared_tensor)


def demonstrate_tensor_dtypes() -> None:
    """Show integer and floating-point tensor data types."""
    int_tensor = torch.tensor([1, 2, 3])
    float_tensor = torch.tensor([1.0, 2.0, 3.0])
    converted_tensor = int_tensor.to(torch.float32)

    print("\n--- Tensor data types ---")
    print("Integer tensor dtype:", int_tensor.dtype)
    print("Float tensor dtype:", float_tensor.dtype)
    print("Converted tensor dtype:", converted_tensor.dtype)


def demonstrate_tensor_operations() -> None:
    """Show shape, reshape, transpose, and matrix multiplication."""
    tensor_2d = torch.tensor([
        [1, 2, 3],
        [4, 5, 6],
    ])

    print("\n--- Tensor operations ---")
    print("Original tensor:\n", tensor_2d)
    print("Shape:", tensor_2d.shape)
    print("Reshaped to 3x2:\n", tensor_2d.reshape(3, 2))
    print("Viewed as 3x2:\n", tensor_2d.view(3, 2))
    print("Transposed:\n", tensor_2d.T)
    print("Matrix multiplication:\n", tensor_2d @ tensor_2d.T)


# ============================================================
# 3. Computation graph and loss
# ============================================================

def demonstrate_simple_computation_graph() -> None:
    """Build a tiny one-neuron computation graph."""
    true_label = torch.tensor([1.0])
    input_feature = torch.tensor([1.1])
    weight = torch.tensor([2.2])
    bias = torch.tensor([0.0])

    net_input = input_feature * weight + bias
    prediction = torch.sigmoid(net_input)

    loss = F.binary_cross_entropy(prediction, true_label)

    print("\n--- Simple computation graph ---")
    print("Prediction:", prediction.item())
    print("Loss:", loss.item())


# ============================================================
# 4. Automatic differentiation
# ============================================================

def demonstrate_autograd() -> None:
    """Compute gradients with backward propagation."""
    true_label = torch.tensor([1.0])
    input_feature = torch.tensor([1.1])

    weight = torch.tensor([2.2], requires_grad=True)
    bias = torch.tensor([0.0], requires_grad=True)

    net_input = input_feature * weight + bias
    prediction = torch.sigmoid(net_input)

    loss = F.binary_cross_entropy(prediction, true_label)
    loss.backward()

    print("\n--- Automatic differentiation ---")
    print("Loss:", loss.item())
    print("Gradient for weight:", weight.grad)
    print("Gradient for bias:", bias.grad)


# ============================================================
# 5. Neural network definition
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
        """Return raw logits."""
        return self.layers(x)


def demonstrate_model_creation() -> None:
    """Create a model and inspect its parameters."""
    torch.manual_seed(123)

    model = NeuralNetwork(num_inputs=50, num_outputs=3)

    num_trainable_params = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    random_input = torch.rand((1, 50))

    with torch.no_grad():
        logits = model(random_input)
        probabilities = torch.softmax(logits, dim=1)

    print("\n--- Model creation ---")
    print(model)
    print("Trainable parameters:", num_trainable_params)
    print("First layer weight shape:", model.layers[0].weight.shape)
    print("Logits:", logits)
    print("Probabilities:", probabilities)


# ============================================================
# 6. Dataset and dataloader
# ============================================================

class ToyDataset(Dataset):
    """Small dataset wrapper for features and labels."""

    def __init__(self, features: torch.Tensor, labels: torch.Tensor) -> None:
        self.features = features
        self.labels = labels

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.features[index], self.labels[index]

    def __len__(self) -> int:
        return self.labels.shape[0]


def create_toy_data() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Create small training and test datasets."""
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


def create_data_loaders(
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    x_test: torch.Tensor,
    y_test: torch.Tensor,
    batch_size: int = 2,
) -> tuple[DataLoader, DataLoader]:
    """Create training and test dataloaders."""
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


def inspect_batches(train_loader: DataLoader) -> None:
    """Print batches from the training dataloader."""
    print("\n--- Training batches ---")

    for batch_index, (features, labels) in enumerate(train_loader, start=1):
        print(f"Batch {batch_index}:")
        print("Features:\n", features)
        print("Labels:", labels)


# ============================================================
# 7. Training and evaluation
# ============================================================

def train_model(
    model: NeuralNetwork,
    train_loader: DataLoader,
    num_epochs: int = 3,
    learning_rate: float = 0.5,
) -> None:
    """Train the model using cross-entropy loss."""
    optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate)

    print("\n--- Training ---")

    for epoch in range(num_epochs):
        model.train()

        for batch_index, (features, labels) in enumerate(train_loader, start=1):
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


def predict_classes(model: NeuralNetwork, features: torch.Tensor) -> torch.Tensor:
    """Predict class labels from input features."""
    model.eval()

    with torch.no_grad():
        logits = model(features)

    return torch.argmax(logits, dim=1)


def compute_accuracy(model: NeuralNetwork, dataloader: DataLoader) -> float:
    """Compute classification accuracy."""
    model.eval()

    correct = 0
    total = 0

    for features, labels in dataloader:
        predictions = predict_classes(model, features)

        correct += torch.sum(predictions == labels).item()
        total += labels.shape[0]

    return correct / total


def evaluate_model(
    model: NeuralNetwork,
    train_loader: DataLoader,
    test_loader: DataLoader,
) -> None:
    """Print train and test accuracy."""
    train_accuracy = compute_accuracy(model, train_loader)
    test_accuracy = compute_accuracy(model, test_loader)

    print("\n--- Evaluation ---")
    print(f"Train accuracy: {train_accuracy:.2f}")
    print(f"Test accuracy: {test_accuracy:.2f}")


# ============================================================
# 8. Saving and loading
# ============================================================

def save_model(model: NeuralNetwork, path: Path) -> None:
    """Save model weights."""
    torch.save(model.state_dict(), path)
    print(f"\nModel saved to: {path}")


def load_model(path: Path) -> NeuralNetwork:
    """Load model weights into a fresh model instance."""
    model = NeuralNetwork(num_inputs=2, num_outputs=2)
    model.load_state_dict(torch.load(path, weights_only=True))
    model.eval()

    print(f"Model loaded from: {path}")

    return model


# ============================================================
# 9. Main script
# ============================================================

def main() -> None:
    """Run the full PyTorch introduction workflow."""
    torch.manual_seed(123)
    torch.set_printoptions(sci_mode=False)

    print_environment_info()

    demonstrate_tensor_creation()
    demonstrate_numpy_memory_sharing()
    demonstrate_tensor_dtypes()
    demonstrate_tensor_operations()

    demonstrate_simple_computation_graph()
    demonstrate_autograd()

    demonstrate_model_creation()

    x_train, y_train, x_test, y_test = create_toy_data()

    train_loader, test_loader = create_data_loaders(
        x_train=x_train,
        y_train=y_train,
        x_test=x_test,
        y_test=y_test,
        batch_size=2,
    )

    inspect_batches(train_loader)

    model = NeuralNetwork(num_inputs=2, num_outputs=2)

    train_model(
        model=model,
        train_loader=train_loader,
        num_epochs=3,
        learning_rate=0.5,
    )

    evaluate_model(
        model=model,
        train_loader=train_loader,
        test_loader=test_loader,
    )

    model_path = Path("my-from-scratch_llm\pytorch\model.pth")
    save_model(model, model_path)

    reloaded_model = load_model(model_path)

    test_predictions = predict_classes(reloaded_model, x_test)

    print("\n--- Reloaded model test predictions ---")
    print("Predictions:", test_predictions)
    print("True labels:", y_test)


if __name__ == "__main__":
    main()