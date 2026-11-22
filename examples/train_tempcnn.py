import copy
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchgeo.datasets import AirQuality
from TempCNN import TempCNN

dataset = AirQuality(
    root="data/air_quality",
    input_steps=24,
    target_steps=6,
    input_features=["PT08.S1(CO)"],
    target_features=["PT08.S1(CO)"],
)

# split the data 70 % for trainning, 15% for validation and 15% for test.
n = len(dataset)
train_end = int(0.70 * n)
val_end = int(0.85 * n)
gap = dataset.input_steps + dataset.target_steps - 1

train_data = Subset(dataset, range(0, train_end))
val_data = Subset(dataset, range(train_end + gap, val_end))
test_data = Subset(dataset, range(val_end + gap, n))

# Normalization
train_x = torch.cat(
    [
        train_data[i]["input"] 
        for i in range(len(train_data))
    ],
    dim=0,
)

mean = train_x.mean(dim=0)
std = train_x.std(dim=0, unbiased=False).clamp_min(1e-6)

train_loader = DataLoader(train_data, batch_size=32, shuffle=True)
val_loader = DataLoader(val_data, batch_size=32)
test_loader = DataLoader(test_data, batch_size=32)

# intial the TempCNN model, this setting is particular for air_quality
model = TempCNN(
    input_size=1,
    hidden_size=32,
    num_layers=2,
    output_sequence_len=6,
)

criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)


# Evaluation
@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    total_abs = 0.0
    total_sq = 0.0
    count = 0

    for batch in loader:
        x = (batch["input"] - mean) / std
        y = batch["target"]

        prediction = model(x) * std + mean
        error = prediction - y

        total_abs += error.abs().sum().item()
        total_sq += error.square().sum().item()
        count += y.numel()

    return total_abs / count, (total_sq / count) ** 0.5


# Training
best_val_mae = float("inf")
best_state = None

for epoch in range(20):
    model.train()
    total_loss = 0.0

    for batch in train_loader:
        x = (batch["input"] - mean) / std
        y = (batch["target"] - mean) / std

        optimizer.zero_grad()
        prediction = model(x)
        loss = criterion(prediction, y)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * x.size(0)

    train_loss = total_loss / len(train_data)
    val_mae, val_rmse = evaluate(model, val_loader)

    if val_mae < best_val_mae:
        best_val_mae = val_mae
        best_state = copy.deepcopy(model.state_dict())

    print(
        f"Epoch {epoch+1}: "
        f"Train Loss={train_loss:.4f}, "
        f"Val MAE={val_mae:.4f}, "
        f"Val RMSE={val_rmse:.4f}"
    )

model.load_state_dict(best_state)
test_mae, test_rmse = evaluate(model, test_loader)

print(f"TempCNN Test MAE: {test_mae:.4f}")
print(f"TempCNN Test RMSE: {test_rmse:.4f}")
print("Parameters:", sum(p.numel() for p in model.parameters()))
