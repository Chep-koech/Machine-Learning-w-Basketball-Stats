# Course: COS 570
# Name: Faith Chepkoech.

"""
Concept
1. Create a script to load and partition the data.
2. Then, we'll create the neural network model and training pipeline.
3. Finally, we'll evaluate the results using both partitioning methods.

The solution addresses breakdown of the key components:

1. Data Preprocessing:
    - Created a custom `BasketballDataset` class for PyTorch.
    - Implemented two partitioning methods:
    - By year (using 2023-2024 as test set).
    - By school (15% random selection).
    - Standardized features using StandardScaler.

2. Model Architecture:
   - Created a neural network with 4 layers.
   - Used ReLU activation functions.
   - Implemented dropout for regularization.
   - The architecture progressively reduces dimensions.

3. Training Pipeline:
   - Implemented batch training.
   - Added validation during training.
   - Used MSE loss and Adam optimizer.
   - Included progress monitoring.

4. Evaluation:
   - Calculates multiple metrics:
     - Mean Squared Error (MSE).
     - Mean Absolute Error (MAE).
     - R-squared (R2) score.
"""
import pandas as pd
import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler



# Define the dataset
class BasketballDataset(Dataset):
    def __init__(self, features, labels, games_played):
        self.features = torch.FloatTensor(features)
        self.labels = torch.FloatTensor(labels)
        self.games_played = torch.FloatTensor(games_played)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.features[idx], self.labels[idx], self.games_played[idx]


# Define the model
class WinPredictor(nn.Module):
    def __init__(self, input_size):
        super(WinPredictor, self).__init__()
        self.network = nn.Sequential(
            nn.Linear(input_size, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 1),
            nn.Sigmoid()  # Added to bound output between 0 and 1
        )

    def forward(self, x):
        return self.network(x)


# Data preprocessing
def preprocess_data(data_path, partition_method='year'):
    df = pd.read_csv(data_path)

    # Extract games played separately
    games_played = df.iloc[:, 1].values  # column 1 (Games Played)
    features = df.iloc[:, 1:13].values  # columns 1-12
    labels = df.iloc[:, 0].values  # column 0 (Wins)

    # Convert wins to win percentage for training
    win_percentages = labels / games_played

    if partition_method == 'year':
        test_years = [2023, 2024]
        train_mask = ~df['YEAR'].isin(test_years)
        test_mask = df['YEAR'].isin(test_years)

        X_train = features[train_mask]
        y_train = win_percentages[train_mask]
        g_train = games_played[train_mask]
        X_test = features[test_mask]
        y_test = win_percentages[test_mask]
        g_test = games_played[test_mask]

    else:  # partition_method == 'school'
        unique_schools = df['TEAM'].unique()
        test_schools = np.random.choice(unique_schools, size=int(len(unique_schools) * 0.15), replace=False)

        test_mask = df['TEAM'].isin(test_schools)
        X_train = features[~test_mask]
        y_train = win_percentages[~test_mask]
        g_train = games_played[~test_mask]
        X_test = features[test_mask]
        y_test = win_percentages[test_mask]
        g_test = games_played[test_mask]

    # Standardize features
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    return X_train, X_test, y_train, y_test, g_train, g_test


# Training function
def train_model(model, train_loader, val_loader, criterion, optimizer, num_epochs=100):
    train_losses = []
    val_losses = []

    for epoch in range(num_epochs):
        model.train()
        train_loss = 0
        for features, labels, games in train_loader:
            optimizer.zero_grad()
            outputs = model(features)
            loss = criterion(outputs.squeeze(), labels)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()

        model.eval()
        val_loss = 0
        with torch.no_grad():
            for features, labels, games in val_loader:
                outputs = model(features)
                loss = criterion(outputs.squeeze(), labels)
                val_loss += loss.item()

        train_losses.append(train_loss / len(train_loader))
        val_losses.append(val_loss / len(val_loader))

        if epoch % 10 == 0:
            print(f'Epoch [{epoch}/{num_epochs}], Train Loss: {train_losses[-1]:.4f}, Val Loss: {val_losses[-1]:.4f}')

    return train_losses, val_losses


# Evaluation function
def evaluate_model(model, test_loader):
    model.eval()
    predictions = []
    actuals = []
    games = []

    with torch.no_grad():
        for features, labels, games_played in test_loader:
            outputs = model(features)
            # Convert predictions back to number of wins
            pred_wins = (outputs.squeeze() * games_played).round()
            actual_wins = (labels * games_played).round()

            predictions.extend(pred_wins.tolist())
            actuals.extend(actual_wins.tolist())
            games.extend(games_played.tolist())

    predictions = np.array(predictions)
    actuals = np.array(actuals)
    games = np.array(games)

    # Calculate various error metrics
    mse = np.mean((predictions - actuals) ** 2)
    mae = np.mean(np.abs(predictions - actuals))
    r2 = 1 - np.sum((actuals - predictions) ** 2) / np.sum((actuals - actuals.mean()) ** 2)

    # Calculate win-specific metrics
    avg_win_error = mae  # Average error in number of wins
    max_win_error = np.max(np.abs(predictions - actuals))  # Maximum error in wins
    win_accuracy_within_2 = np.mean(np.abs(predictions - actuals) <= 2) * 100  # % predictions within 2 wins
    win_accuracy_within_4 = np.mean(np.abs(predictions - actuals) <= 4) * 100  # % predictions within 4 wins

    # Validate predictions
    invalid_predictions = np.sum((predictions < 0) | (predictions > games))

    return {
        'MSE': mse,
        'MAE (avg win error)': mae,
        'R2': r2,
        'Max Win Error': max_win_error,
        'Predictions Within 2 Wins (%)': win_accuracy_within_2,
        'Predictions Within 4 Wins (%)': win_accuracy_within_4,
        'Invalid Predictions': invalid_predictions
    }


# Main function
def main():
    torch.manual_seed(42)
    np.random.seed(42)

    data_path = "C:\\New folder\\Ms DSE\\COS 570\\Projects\\HWK\\HWK5\\basketball\\homework5_data.csv"
    partitioning_methods = ['year', 'school']
    results = {}

    for method in partitioning_methods:
        print(f"\nTraining with {method}-based partitioning:")

        # Preprocess data
        X_train, X_test, y_train, y_test, g_train, g_test = preprocess_data(data_path, method)

        # Create datasets and dataloaders
        train_dataset = BasketballDataset(X_train, y_train, g_train)
        test_dataset = BasketballDataset(X_test, y_test, g_test)

        train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
        test_loader = DataLoader(test_dataset, batch_size=32)

        # Initialize model, loss function, and optimizer
        model = WinPredictor(input_size=12)
        criterion = nn.MSELoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

        # Train the model
        train_losses, val_losses = train_model(model, train_loader, test_loader, criterion, optimizer)

        # Evaluate the model
        results[method] = evaluate_model(model, test_loader)
        print(f"\nResults for {method}-based partitioning:")
        for metric, value in results[method].items():
            print(f"{metric}: {value:.4f}")


if __name__ == "__main__":
    main()
