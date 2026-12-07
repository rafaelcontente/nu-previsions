import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import MinMaxScaler

class TimeSeriesDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)
    
    def __len__(self):
        return len(self.X)
    
    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

class LSTMForecaster(nn.Module):
    def __init__(self, input_size=1, hidden_size=64, num_layers=2, dropout=0.2):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, 
                           batch_first=True, dropout=dropout)
        self.fc = nn.Linear(hidden_size, 1)
    
    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        return self.fc(lstm_out[:, -1, :])

class LSTMPriceForecaster:
    def __init__(self, lookback=60, horizon=5, epochs=50, batch_size=32):
        self.lookback = lookback
        self.horizon = horizon
        self.epochs = epochs
        self.batch_size = batch_size
        self.scaler = MinMaxScaler()
        self.model = None
    
    def prepare_data(self, df: pd.DataFrame):
        close = df["Close"].values.reshape(-1, 1)
        scaled = self.scaler.fit_transform(close)
        
        X, y = [], []
        for i in range(len(scaled) - self.lookback - self.horizon):
            X.append(scaled[i:i+self.lookback])
            y.append(scaled[i+self.lookback+self.horizon-1])
        
        return np.array(X), np.array(y)
    
    def train(self, df: pd.DataFrame):
        X, y = self.prepare_data(df)
        split = int(len(X) * 0.8)
        X_train, X_test = X[:split], X[split:]
        y_train, y_test = y[:split], y[split:]
        
        train_ds = TimeSeriesDataset(X_train, y_train)
        train_loader = DataLoader(train_ds, batch_size=self.batch_size, shuffle=True)
        
        self.model = LSTMForecaster(input_size=1, hidden_size=64, num_layers=2)
        optimizer = torch.optim.Adam(self.model.parameters(), lr=0.001)
        criterion = nn.MSELoss()
        
        self.model.train()
        for epoch in range(self.epochs):
            epoch_loss = 0
            for X_batch, y_batch in train_loader:
                optimizer.zero_grad()
                pred = self.model(X_batch)
                loss = criterion(pred, y_batch)
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item()
        
        return float(epoch_loss / len(train_loader))
    
    def predict(self, df: pd.DataFrame, n_steps: int = 5) -> np.ndarray:
        if self.model is None:
            raise ValueError("Model not trained")
        
        close = df["Close"].values.reshape(-1, 1)
        scaled = self.scaler.transform(close)
        
        predictions = []
        current_seq = scaled[-self.lookback:]
        
        self.model.eval()
        with torch.no_grad():
            for _ in range(n_steps):
                X = torch.tensor([current_seq], dtype=torch.float32)
                pred = self.model(X).item()
                predictions.append(pred)
                current_seq = np.vstack([current_seq[1:], [[pred]]])
        
        predictions = np.array(predictions).reshape(-1, 1)
        return self.scaler.inverse_transform(predictions).flatten()
