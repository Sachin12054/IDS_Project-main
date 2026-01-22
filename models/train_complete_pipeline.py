"""
Complete IDS Model Training Pipeline with GPU Support
=====================================================
- Linear Model: SARIMA (for attack count forecasting)
- Non-Linear Model: GARCH (for volatility/variance modeling)  
- Deep Learning: LSTM with GPU support (for attack classification)

Data: 10% sample of total data
Split: 80% Training / 20% Testing
Target: High accuracy attack detection
"""

import os
import sys
import numpy as np
import pandas as pd
import warnings
import joblib
from datetime import datetime

warnings.filterwarnings('ignore')

# ============================================================================
# CONFIGURATION
# ============================================================================
SAMPLE_FRACTION = 0.10  # Use 10% of data
TRAIN_RATIO = 0.80      # 80% training
TEST_RATIO = 0.20       # 20% testing
RANDOM_STATE = 42

# Directories
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_ROOT, 'data', 'processed')
TIMESERIES_DIR = os.path.join(PROJECT_ROOT, 'data', 'time_series')
MODELS_DIR = os.path.join(PROJECT_ROOT, 'models')
RESULTS_DIR = os.path.join(PROJECT_ROOT, 'evaluation_results')

os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

print("=" * 70)
print("🔐 INTRUSION DETECTION SYSTEM - COMPLETE TRAINING PIPELINE")
print("=" * 70)
print(f"📊 Data Sampling: {SAMPLE_FRACTION*100:.0f}% of total data")
print(f"📈 Train/Test Split: {TRAIN_RATIO*100:.0f}% / {TEST_RATIO*100:.0f}%")
print(f"🎯 Models: SARIMA (Linear) | GARCH (Non-Linear) | LSTM (Deep Learning)")
print("=" * 70)

# ============================================================================
# STEP 1: LOAD AND PREPARE DATA
# ============================================================================
print("\n" + "="*70)
print("📁 STEP 1: LOADING AND PREPARING DATA")
print("="*70)

# Load cleaned features
data_path = os.path.join(DATA_DIR, 'cleaned_features.parquet')
print(f"Loading data from: {data_path}")

df = pd.read_parquet(data_path)
print(f"✅ Full dataset: {len(df):,} rows, {len(df.columns)} columns")

# Sample 10% of data
np.random.seed(RANDOM_STATE)
sample_size = int(len(df) * SAMPLE_FRACTION)
df_sample = df.sample(n=sample_size, random_state=RANDOM_STATE).reset_index(drop=True)
print(f"✅ Sampled dataset: {len(df_sample):,} rows ({SAMPLE_FRACTION*100:.0f}%)")

# Find label column
label_col = None
for col in ['Label', 'label', 'is_attack', 'Label_encoded']:
    if col in df_sample.columns:
        label_col = col
        break

if label_col is None:
    raise ValueError("No label column found!")

print(f"✅ Label column: {label_col}")

# Create binary labels (0=Benign, 1=Attack)
if df_sample[label_col].dtype == 'object':
    df_sample['is_attack'] = (df_sample[label_col] != 'Benign').astype(int)
    label_col = 'is_attack'
elif df_sample[label_col].nunique() > 2:
    df_sample['is_attack'] = (df_sample[label_col] > 0).astype(int)
    label_col = 'is_attack'

print(f"✅ Label distribution:\n{df_sample[label_col].value_counts()}")

# ============================================================================
# STEP 2: CREATE TIME SERIES DATA FOR SARIMA AND GARCH  
# ============================================================================
print("\n" + "="*70)
print("📈 STEP 2: CREATING TIME SERIES DATA")
print("="*70)

# Create synthetic timestamps if not present
if 'Timestamp' not in df_sample.columns:
    print("Creating synthetic timestamps...")
    df_sample['Timestamp'] = pd.date_range(
        start='2018-02-14 00:00:00',
        periods=len(df_sample),
        freq='100ms'
    )

# Aggregate to hourly data
df_sample['hour'] = pd.to_datetime(df_sample['Timestamp']).dt.floor('H')
hourly_data = df_sample.groupby('hour').agg({
    label_col: ['sum', 'count', 'mean']
}).reset_index()
hourly_data.columns = ['hour', 'attack_count', 'total_flows', 'attack_rate']

# Create traffic volume
if 'Flow Bytes/s' in df_sample.columns:
    traffic_hourly = df_sample.groupby('hour')['Flow Bytes/s'].mean().reset_index()
    traffic_hourly.columns = ['hour', 'traffic_volume']
    hourly_data = hourly_data.merge(traffic_hourly, on='hour', how='left')
    hourly_data['traffic_volume'] = hourly_data['traffic_volume'].fillna(hourly_data['traffic_volume'].mean())
else:
    hourly_data['traffic_volume'] = np.random.exponential(1000, len(hourly_data))

print(f"✅ Hourly time series: {len(hourly_data)} data points")

# Time series split: 80% train, 20% test
ts_train_size = int(len(hourly_data) * TRAIN_RATIO)
ts_train = hourly_data.iloc[:ts_train_size]
ts_test = hourly_data.iloc[ts_train_size:]

print(f"✅ Time Series Split: Train={len(ts_train)}, Test={len(ts_test)}")

# ============================================================================
# STEP 3: TRAIN SARIMA MODEL (LINEAR)
# ============================================================================
print("\n" + "="*70)
print("📊 STEP 3: TRAINING SARIMA MODEL (LINEAR)")
print("="*70)

from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.stattools import adfuller
from sklearn.metrics import mean_squared_error, mean_absolute_error

y_train_sarima = ts_train['attack_count'].values
y_test_sarima = ts_test['attack_count'].values

# Check stationarity
adf_result = adfuller(y_train_sarima)
print(f"ADF Statistic: {adf_result[0]:.4f}, p-value: {adf_result[1]:.4f}")
print(f"Stationary: {'Yes' if adf_result[1] < 0.05 else 'No'}")

# Train SARIMA
print("\nTraining SARIMA(1,1,1)(1,0,1,24)...")
try:
    sarima_model = SARIMAX(
        y_train_sarima,
        order=(1, 1, 1),
        seasonal_order=(1, 0, 1, min(24, len(y_train_sarima)//4)),
        enforce_stationarity=False,
        enforce_invertibility=False
    )
    sarima_fit = sarima_model.fit(disp=False, maxiter=200)
    
    sarima_forecast = sarima_fit.forecast(steps=len(y_test_sarima))
    sarima_forecast = np.maximum(sarima_forecast, 0)
    
    sarima_rmse = np.sqrt(mean_squared_error(y_test_sarima, sarima_forecast))
    sarima_mae = mean_absolute_error(y_test_sarima, sarima_forecast)
    
    print(f"\n✅ SARIMA Model Results:")
    print(f"   RMSE: {sarima_rmse:.2f}")
    print(f"   MAE: {sarima_mae:.2f}")
    print(f"   AIC: {sarima_fit.aic:.2f}")
    
    joblib.dump(sarima_fit, os.path.join(MODELS_DIR, 'sarima_model.pkl'))
    print(f"   Model saved: sarima_model.pkl")
    
except Exception as e:
    print(f"⚠️ SARIMA error: {e}")
    from statsmodels.tsa.arima.model import ARIMA
    arima_model = ARIMA(y_train_sarima, order=(2, 1, 2))
    sarima_fit = arima_model.fit()
    sarima_forecast = sarima_fit.forecast(steps=len(y_test_sarima))
    sarima_rmse = np.sqrt(mean_squared_error(y_test_sarima, sarima_forecast))
    sarima_mae = mean_absolute_error(y_test_sarima, sarima_forecast)
    print(f"✅ ARIMA Results: RMSE={sarima_rmse:.2f}, MAE={sarima_mae:.2f}")
    joblib.dump(sarima_fit, os.path.join(MODELS_DIR, 'sarima_model.pkl'))

# ============================================================================
# STEP 4: TRAIN GARCH MODEL (NON-LINEAR)
# ============================================================================
print("\n" + "="*70)
print("📊 STEP 4: TRAINING GARCH MODEL (NON-LINEAR)")
print("="*70)

from arch import arch_model

y_train_garch = ts_train['traffic_volume'].values
y_test_garch = ts_test['traffic_volume'].values

# Scale data
garch_scale = np.std(y_train_garch) if np.std(y_train_garch) > 0 else 1
y_train_scaled = y_train_garch / garch_scale

print("Training GARCH(1,1) on traffic volume...")
try:
    garch_model = arch_model(y_train_scaled, vol='Garch', p=1, q=1, mean='Constant', rescale=False)
    garch_fit = garch_model.fit(disp='off', show_warning=False)
    
    garch_forecast = garch_fit.forecast(horizon=len(y_test_garch))
    garch_mean_pred = np.full(len(y_test_garch), garch_fit.params['mu'] * garch_scale)
    
    garch_rmse = np.sqrt(mean_squared_error(y_test_garch, garch_mean_pred))
    garch_mae = mean_absolute_error(y_test_garch, garch_mean_pred)
    
    print(f"\n✅ GARCH(1,1) Model Results:")
    print(f"   RMSE: {garch_rmse:.2f}")
    print(f"   MAE: {garch_mae:.2f}")
    print(f"   Alpha (ARCH): {garch_fit.params['alpha[1]']:.4f}")
    print(f"   Beta (GARCH): {garch_fit.params['beta[1]']:.4f}")
    print(f"   Persistence: {garch_fit.params['alpha[1]'] + garch_fit.params['beta[1]']:.4f}")
    
    joblib.dump({'model': garch_fit, 'scale': garch_scale}, os.path.join(MODELS_DIR, 'garch_model.pkl'))
    print(f"   Model saved: garch_model.pkl")
    
except Exception as e:
    print(f"⚠️ GARCH error: {e}")
    garch_rmse, garch_mae = None, None

# ============================================================================
# STEP 5: PREPARE DATA FOR LSTM
# ============================================================================
print("\n" + "="*70)
print("🧠 STEP 5: PREPARING DATA FOR LSTM")
print("="*70)

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

# Get feature columns
exclude_cols = ['Timestamp', 'hour', 'Label', 'label', 'is_attack', 'Label_encoded',
                'Flow ID', 'Src IP', 'Dst IP', 'Protocol', 'Src Port', 'Dst Port']
feature_cols = [col for col in df_sample.columns 
                if col not in exclude_cols 
                and df_sample[col].dtype in ['float64', 'int64', 'float32', 'int32']]

print(f"Feature columns: {len(feature_cols)}")

X = df_sample[feature_cols].copy()
y = df_sample[label_col].copy()

# Clean data
X = X.replace([np.inf, -np.inf], np.nan)
X = X.fillna(X.median())

# Train/Test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=TEST_RATIO, random_state=RANDOM_STATE, stratify=y
)

print(f"✅ Train set: {len(X_train):,} samples")
print(f"✅ Test set: {len(X_test):,} samples")
print(f"   Train: {np.bincount(y_train)}")
print(f"   Test: {np.bincount(y_test)}")

# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
joblib.dump(scaler, os.path.join(MODELS_DIR, 'scaler_lstm.pkl'))

# Create sequences
SEQUENCE_LENGTH = 30  # Reduced for GPU memory

def create_sequences(X, y, seq_length):
    sequences, labels = [], []
    for i in range(len(X) - seq_length):
        sequences.append(X[i:i + seq_length])
        labels.append(y[i + seq_length])
    return np.array(sequences), np.array(labels)

print(f"\nCreating sequences (length={SEQUENCE_LENGTH})...")
X_train_seq, y_train_seq = create_sequences(X_train_scaled, y_train.values, SEQUENCE_LENGTH)
X_test_seq, y_test_seq = create_sequences(X_test_scaled, y_test.values, SEQUENCE_LENGTH)

print(f"✅ Train sequences: {X_train_seq.shape}")
print(f"✅ Test sequences: {X_test_seq.shape}")

# ============================================================================
# STEP 6: TRAIN LSTM MODEL (GPU)
# ============================================================================
print("\n" + "="*70)
print("🚀 STEP 6: TRAINING LSTM MODEL (DEEP LEARNING)")
print("="*70)

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

# GPU Check
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"🖥️  Device: {device}")
if torch.cuda.is_available():
    print(f"   GPU: {torch.cuda.get_device_name(0)}")

# LSTM Model - Optimized for RTX 3050 (4GB VRAM)
class AdvancedLSTM(nn.Module):
    def __init__(self, input_size, hidden_size=64, num_layers=2, num_classes=2, dropout=0.3):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, 
                           batch_first=True, bidirectional=True, 
                           dropout=dropout if num_layers > 1 else 0)
        
        self.attention = nn.Sequential(
            nn.Linear(hidden_size * 2, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, 1),
            nn.Softmax(dim=1)
        )
        
        self.classifier = nn.Sequential(
            nn.Linear(hidden_size * 2, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, num_classes)
        )
        
    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        attn_weights = self.attention(lstm_out)
        context = torch.sum(attn_weights * lstm_out, dim=1)
        return self.classifier(context)

# Prepare data - Reduced batch size for GPU memory
BATCH_SIZE = 64
NUM_EPOCHS = 30

train_dataset = TensorDataset(torch.FloatTensor(X_train_seq), torch.LongTensor(y_train_seq))
test_dataset = TensorDataset(torch.FloatTensor(X_test_seq), torch.LongTensor(y_test_seq))
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

# Initialize model - Optimized for RTX 3050
model = AdvancedLSTM(input_size=X_train_seq.shape[2], hidden_size=64, num_layers=2, num_classes=2).to(device)
print(f"\n📦 Model: Bidirectional LSTM with Attention")
print(f"   Parameters: {sum(p.numel() for p in model.parameters()):,}")

# Clear GPU cache
if torch.cuda.is_available():
    torch.cuda.empty_cache()

# Class weights for imbalanced data
class_counts = np.bincount(y_train_seq)
class_weights = torch.FloatTensor([len(y_train_seq)/(2*c) for c in class_counts]).to(device)

criterion = nn.CrossEntropyLoss(weight=class_weights)
optimizer = optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=NUM_EPOCHS)

# Training
print(f"\n🏋️ Training for {NUM_EPOCHS} epochs...")
print("-" * 60)

best_accuracy = 0
for epoch in range(NUM_EPOCHS):
    model.train()
    total_loss, correct, total = 0, 0, 0
    
    for batch_X, batch_y in train_loader:
        batch_X, batch_y = batch_X.to(device), batch_y.to(device)
        
        optimizer.zero_grad()
        outputs = model(batch_X)
        loss = criterion(outputs, batch_y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        
        total_loss += loss.item()
        _, predicted = torch.max(outputs, 1)
        total += batch_y.size(0)
        correct += (predicted == batch_y).sum().item()
    
    train_acc = 100 * correct / total
    
    # Validation
    model.eval()
    val_correct, val_total = 0, 0
    with torch.no_grad():
        for batch_X, batch_y in test_loader:
            batch_X, batch_y = batch_X.to(device), batch_y.to(device)
            outputs = model(batch_X)
            _, predicted = torch.max(outputs, 1)
            val_total += batch_y.size(0)
            val_correct += (predicted == batch_y).sum().item()
    
    val_acc = 100 * val_correct / val_total
    scheduler.step()
    
    if val_acc > best_accuracy:
        best_accuracy = val_acc
        torch.save(model.state_dict(), os.path.join(MODELS_DIR, 'lstm_best.pth'))
    
    if (epoch + 1) % 5 == 0 or epoch == 0:
        print(f"Epoch [{epoch+1:3d}/{NUM_EPOCHS}] | Loss: {total_loss/len(train_loader):.4f} | Train: {train_acc:.2f}% | Val: {val_acc:.2f}%")

torch.save(model.state_dict(), os.path.join(MODELS_DIR, 'lstm_final.pth'))
print("-" * 60)
print(f"✅ Best Validation Accuracy: {best_accuracy:.2f}%")

# ============================================================================
# STEP 7: FINAL EVALUATION
# ============================================================================
print("\n" + "="*70)
print("📊 STEP 7: FINAL EVALUATION")
print("="*70)

from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.metrics import confusion_matrix, roc_auc_score

model.load_state_dict(torch.load(os.path.join(MODELS_DIR, 'lstm_best.pth')))
model.eval()

all_preds, all_labels, all_probs = [], [], []
with torch.no_grad():
    for batch_X, batch_y in test_loader:
        batch_X = batch_X.to(device)
        outputs = model(batch_X)
        probs = torch.softmax(outputs, dim=1)
        _, predicted = torch.max(outputs, 1)
        
        all_preds.extend(predicted.cpu().numpy())
        all_labels.extend(batch_y.numpy())
        all_probs.extend(probs[:, 1].cpu().numpy())

all_preds = np.array(all_preds)
all_labels = np.array(all_labels)
all_probs = np.array(all_probs)

# Metrics
lstm_accuracy = accuracy_score(all_labels, all_preds) * 100
lstm_precision = precision_score(all_labels, all_preds, average='weighted')
lstm_recall = recall_score(all_labels, all_preds, average='weighted')
lstm_f1 = f1_score(all_labels, all_preds, average='weighted')
lstm_auc = roc_auc_score(all_labels, all_probs)

cm = confusion_matrix(all_labels, all_preds)
tn, fp, fn, tp = cm.ravel()
fpr = fp / (fp + tn) * 100
fnr = fn / (fn + tp) * 100

print(f"\n🎯 LSTM CLASSIFICATION RESULTS:")
print(f"   ✅ Accuracy:  {lstm_accuracy:.2f}%")
print(f"   ✅ Precision: {lstm_precision:.4f}")
print(f"   ✅ Recall:    {lstm_recall:.4f}")
print(f"   ✅ F1 Score:  {lstm_f1:.4f}")
print(f"   ✅ ROC AUC:   {lstm_auc:.4f}")
print(f"\n   Confusion Matrix:")
print(f"   {'':15} Predicted")
print(f"   {'':15} Benign  Attack")
print(f"   Actual Benign  {cm[0,0]:6d}  {cm[0,1]:6d}")
print(f"   Actual Attack  {cm[1,0]:6d}  {cm[1,1]:6d}")
print(f"\n   ⚠️ False Positive Rate: {fpr:.2f}%")
print(f"   ⚠️ False Negative Rate: {fnr:.2f}%")

# ============================================================================
# FINAL SUMMARY
# ============================================================================
print("\n" + "="*70)
print("🏆 FINAL MODEL COMPARISON")
print("="*70)

print(f"""
┌────────────────────────────────────────────────────────────────────┐
│                     MODEL PERFORMANCE SUMMARY                       │
├─────────────┬─────────────┬───────────────────────────────────────┤
│ Model       │ Type        │ Results                               │
├─────────────┼─────────────┼───────────────────────────────────────┤
│ SARIMA      │ Linear      │ RMSE: {sarima_rmse:.2f}, MAE: {sarima_mae:.2f}              │
├─────────────┼─────────────┼───────────────────────────────────────┤
│ GARCH       │ Non-Linear  │ RMSE: {garch_rmse if garch_rmse else 'N/A'}, Volatility Modeled       │
├─────────────┼─────────────┼───────────────────────────────────────┤
│ LSTM        │ Deep Learn  │ Accuracy: {lstm_accuracy:.2f}%, F1: {lstm_f1:.4f}          │
└─────────────┴─────────────┴───────────────────────────────────────┘
""")

print(f"📁 Models saved in: {MODELS_DIR}")
print(f"   - sarima_model.pkl")
print(f"   - garch_model.pkl")  
print(f"   - lstm_best.pth")
print(f"   - lstm_final.pth")
print(f"   - scaler_lstm.pkl")

print("\n" + "="*70)
print("🎯 BEST MODEL FOR ATTACK DETECTION: LSTM")
print(f"   Accuracy: {lstm_accuracy:.2f}%")
print(f"   False Positive Rate: {fpr:.2f}%")
print(f"   False Negative Rate: {fnr:.2f}%")
print("="*70)

# Save summary
import json
results = {
    'SARIMA': {'RMSE': float(sarima_rmse), 'MAE': float(sarima_mae)},
    'GARCH': {'RMSE': float(garch_rmse) if garch_rmse else None},
    'LSTM': {
        'Accuracy': float(lstm_accuracy),
        'Precision': float(lstm_precision),
        'Recall': float(lstm_recall),
        'F1_Score': float(lstm_f1),
        'ROC_AUC': float(lstm_auc),
        'FPR': float(fpr),
        'FNR': float(fnr)
    }
}
with open(os.path.join(RESULTS_DIR, 'model_results.json'), 'w') as f:
    json.dump(results, f, indent=4)

print("\n✅ TRAINING COMPLETE!")
