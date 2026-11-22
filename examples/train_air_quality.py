from torchgeo.datasets import AirQuality
from torch.utils.data import DataLoader, Subset
import torch
from seq2seq import Seq2Seq
from torch import nn

import copy

dataset = AirQuality(
    root="data/air_quality",
    input_steps=24,
    target_steps=6,
    input_features=["PT08.S1(CO)"],
    target_features=["PT08.S1(CO)"],
)


n = len(dataset)

# The dataset is divided by 70 % for trainning, 15% for validation and 15% for test.
train_end = int(n * 0.70)
val_end = int(n * 0.85)

print("Total samples:", n)
print("Train boundary:", train_end)
print("Validation boundary:", val_end)

# aim to avoid DATA Leakage
gap = dataset.input_steps + dataset.target_steps - 1

train_dataset = Subset(
    dataset,
    range(0, train_end),
)

val_dataset = Subset(
    dataset,
    range(train_end + gap, val_end),
)

test_dataset = Subset(
    dataset,
    range(val_end + gap, n),
)

train_loader = DataLoader(
    train_dataset,
    batch_size=32,
    shuffle=True,
)

val_loader = DataLoader(
    val_dataset,
    batch_size=32,
    shuffle=False,
)

test_loader = DataLoader(
    test_dataset,
    batch_size=32,
    shuffle=False,
)
# Z-score Normalization
train_x = torch.cat(
    [
        train_dataset[i]["input"]
        for i in range(len(train_dataset))
    ],
    dim=0,
)

print("Train X shape:", train_x.shape)

mean = train_x.mean(dim=0)

std = train_x.std(dim=0, unbiased=False).clamp_min(1e-6)

print("Mean:", mean)
print("Std:", std)


# initial model
model = Seq2Seq(
    input_size=1,
    hidden_size=32,
    num_layers=1,
    output_sequence_len=6,
    network_type="gru",
)

num_parameters = sum(
    p.numel() for p in model.parameters()
)

print("Model parameters:", num_parameters)

# loss function
criterion = nn.MSELoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001,
)

# evaluation 
@torch.no_grad()
def evaluate(model, loader, mean, std):
    model.eval()

    total_abs_error = 0.0
    total_sq_error = 0.0
    total_count = 0

    for batch in loader:
        x = (batch["input"] - mean) / std
        y = batch["target"]

        pred_norm = model(x)
        pred = pred_norm * std + mean

        total_abs_error += (pred - y).abs().sum().item()
        total_sq_error += ((pred - y) ** 2).sum().item()
        total_count += y.numel()

    mae = total_abs_error / total_count
    rmse = (total_sq_error / total_count) ** 0.5

    return mae, rmse


# training loop
def train_model(network_type, num_epochs=20):
    torch.manual_seed(42)

    model = Seq2Seq(
        input_size=1,
        hidden_size=32,
        num_layers=1,
        output_sequence_len=6,
        network_type=network_type,
    )

    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    best_val_mae = float("inf")
    best_state = None

    for epoch in range(num_epochs):
        model.train()
        total_loss = 0.0

        for batch in train_loader:
            x = (batch["input"] - mean) / std
            y = (batch["target"] - mean) / std

            optimizer.zero_grad()
            prediction = model(x, y)
            loss = criterion(prediction, y)

            loss.backward()
            optimizer.step()

            total_loss += loss.item() * x.size(0)

        train_loss = total_loss / len(train_dataset)
        val_mae, val_rmse = evaluate(model, val_loader, mean, std)

        if val_mae < best_val_mae:
            best_val_mae = val_mae
            best_state = copy.deepcopy(model.state_dict())

        print(
            f"{network_type.upper()} | Epoch {epoch+1:02d} | "
            f"Loss={train_loss:.4f} | "
            f"Val MAE={val_mae:.4f} | "
            f"Val RMSE={val_rmse:.4f}"
        )

    model.load_state_dict(best_state)

    test_mae, test_rmse = evaluate(model, test_loader, mean, std)

    return test_mae, test_rmse


network_types = ["rnn", "gru", "lstm", "transformer"]

results = {}

for network_type in network_types:
    print(f"\nTraining {network_type.upper()}...")

    mae, rmse = train_model(network_type)

    results[network_type] = (mae, rmse)

print("\nFinal Test Results")
print(f"{'Model':<15} {'MAE':>10} {'RMSE':>10}")

for name, (mae, rmse) in results.items():
    print(f"{name.upper():<15} {mae:>10.4f} {rmse:>10.4f}")


# Baseline(simple prediction)
def persistence(x, horizon):
    return x[:, -1:, :].expand(-1, horizon, -1)

def evaluate_persistence(loader):
    total_abs = 0.0
    total_sq = 0.0
    total_count = 0

    for batch in loader:
        x = batch["input"]
        y = batch["target"]

        pred = persistence(x, y.size(1))

        error = pred - y

        total_abs += error.abs().sum().item()
        total_sq += error.square().sum().item()
        total_count += y.numel()

    mae = total_abs / total_count
    rmse = (total_sq / total_count) ** 0.5

    return mae, rmse

base_mae, base_rmse = evaluate_persistence(
    test_loader
)

print(f"Persistence: MAE={base_mae:.4f}, RMSE={base_rmse:.4f}")
