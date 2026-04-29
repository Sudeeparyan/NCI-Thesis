import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import MinMaxScaler


class _LSTMNet(nn.Module):
    """2-layer LSTM network for price prediction."""

    def __init__(self, input_size=1, hidden_size=64, num_layers=2, dropout=0.2):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size, hidden_size, num_layers,
            batch_first=True, dropout=dropout,
        )
        self.fc1 = nn.Linear(hidden_size, 32)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(32, 1)

    def forward(self, x):
        out, _ = self.lstm(x)          # (batch, seq, hidden)
        out = out[:, -1, :]             # last time-step
        out = self.relu(self.fc1(out))
        return self.fc2(out)


class LSTMPredictor:
    """LSTM Neural Network for stock price prediction based on historical patterns."""

    def __init__(self, lookback=60, epochs=50, batch_size=32):
        self.lookback = lookback
        self.epochs = epochs
        self.batch_size = batch_size
        self.model = None
        self.scaler = MinMaxScaler(feature_range=(0, 1))
        self.train_history = None
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def _prepare_sequences(self, data: np.ndarray):
        """Create lookback sequences for LSTM training."""
        scaled = self.scaler.fit_transform(data.reshape(-1, 1))
        X, y = [], []
        for i in range(self.lookback, len(scaled)):
            X.append(scaled[i - self.lookback : i, 0])
            y.append(scaled[i, 0])
        return np.array(X), np.array(y)

    def train(self, close_prices: np.ndarray):
        """Train LSTM on historical closing prices. Returns training history dict."""
        X, y = self._prepare_sequences(close_prices)
        # Reshape for PyTorch: (samples, seq_len, features)
        X = X.reshape(X.shape[0], X.shape[1], 1)

        split = int(len(X) * 0.8)
        X_train = torch.FloatTensor(X[:split]).to(self.device)
        y_train = torch.FloatTensor(y[:split]).unsqueeze(1).to(self.device)
        X_val = torch.FloatTensor(X[split:]).to(self.device)
        y_val = torch.FloatTensor(y[split:]).unsqueeze(1).to(self.device)

        train_ds = TensorDataset(X_train, y_train)
        train_loader = DataLoader(train_ds, batch_size=self.batch_size, shuffle=True)

        self.model = _LSTMNet().to(self.device)
        criterion = nn.MSELoss()
        optimiser = torch.optim.Adam(self.model.parameters(), lr=0.001)

        losses, val_losses = [], []
        best_val = float("inf")
        patience, wait = 5, 0
        best_state = None

        for epoch in range(self.epochs):
            # --- train ---
            self.model.train()
            epoch_loss = 0.0
            for xb, yb in train_loader:
                optimiser.zero_grad()
                pred = self.model(xb)
                loss = criterion(pred, yb)
                loss.backward()
                optimiser.step()
                epoch_loss += loss.item() * xb.size(0)
            epoch_loss /= len(train_ds)
            losses.append(epoch_loss)

            # --- validate ---
            self.model.eval()
            with torch.no_grad():
                val_pred = self.model(X_val)
                val_loss = criterion(val_pred, y_val).item()
            val_losses.append(val_loss)

            # early stopping
            if val_loss < best_val:
                best_val = val_loss
                best_state = {k: v.clone() for k, v in self.model.state_dict().items()}
                wait = 0
            else:
                wait += 1
                if wait >= patience:
                    break

        if best_state is not None:
            self.model.load_state_dict(best_state)

        self.train_history = {"loss": losses, "val_loss": val_losses}
        return self.train_history

    @torch.no_grad()
    def predict_future(self, close_prices: np.ndarray, days: int = 7) -> np.ndarray:
        """Recursively predict the next *days* closing prices."""
        self.model.eval()
        scaled = self.scaler.transform(close_prices.reshape(-1, 1))
        current = scaled[-self.lookback:].copy()

        predictions = []
        for _ in range(days):
            inp = torch.FloatTensor(current.reshape(1, self.lookback, 1)).to(self.device)
            pred = self.model(inp).cpu().numpy()[0, 0]
            predictions.append(pred)
            current = np.append(current[1:], [[pred]], axis=0)

        return self.scaler.inverse_transform(
            np.array(predictions).reshape(-1, 1)
        ).flatten()

    @torch.no_grad()
    def evaluate(self, close_prices: np.ndarray) -> dict:
        """Evaluate on the held-out 20 % test split. Returns metrics + arrays."""
        self.model.eval()
        X, y = self._prepare_sequences(close_prices)
        X = X.reshape(X.shape[0], X.shape[1], 1)

        split = int(len(X) * 0.8)
        X_test = torch.FloatTensor(X[split:]).to(self.device)
        y_test = y[split:]

        preds = self.model(X_test).cpu().numpy().flatten()

        y_actual = self.scaler.inverse_transform(y_test.reshape(-1, 1)).flatten()
        y_pred = self.scaler.inverse_transform(preds.reshape(-1, 1)).flatten()

        rmse = float(np.sqrt(np.mean((y_actual - y_pred) ** 2)))
        mae = float(np.mean(np.abs(y_actual - y_pred)))
        mape = float(np.mean(np.abs((y_actual - y_pred) / y_actual)) * 100)

        return {
            "rmse": round(rmse, 4),
            "mae": round(mae, 4),
            "mape": round(mape, 2),
            "actual": y_actual.tolist(),
            "predicted": y_pred.tolist(),
        }
