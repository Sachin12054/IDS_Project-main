"""
IMPROVED IDS Model Training Pipeline with GPU Support
======================================================
Fixes: Class imbalance, Learning rate, Better architecture
Models: SARIMA (Linear), GARCH (Non-Linear), LSTM (Deep Learning)
"""

import os
import sys
import numpy as np
import pandas as pd
import warnings
import joblib

warnings.filterwarnings('ignore')

# Directories
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_ROOT, 'data', 'processed')
MODELS_DIR = os.path.join(PROJECT_ROOT, 'models')
RESULTS_DIR = os.path.join(PROJECT_ROOT, 'evaluation_results')

os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

# Configuration
SAMPLE_FRACTION = 0.10
TRAIN_RATIO = 0.80
RANDOM_STATE = 42

print("=" * 70)
print("🔐 IDS TRAINING PIPELINE - IMPROVED VERSION")
print("=" * 70)

# ============================================================================
# STEP 1: LOAD DATA
# ============================================================================
print("\n📁 STEP 1: LOADING DATA")
print("-" * 50)

df = pd.read_parquet(os.path.join(DATA_DIR, 'cleaned_features.parquet'))
print(f"✅ Full dataset: {len(df):,} rows")

# Sample 10%
np.random.seed(RANDOM_STATE)
df_sample = df.sample(n=int(len(df) * SAMPLE_FRACTION), random_state=RANDOM_STATE).reset_index(drop=True)
print(f"✅ Sampled: {len(df_sample):,} rows (10%)")

# Create binary labels
label_col = 'Label' if 'Label' in df_sample.columns else 'label'
if df_sample[label_col].dtype == 'object':
    df_sample['is_attack'] = (df_sample[label_col] != 'Benign').astype(int)
else:
    df_sample['is_attack'] = (df_sample[label_col] > 0).astype(int)

print(f"✅ Class distribution:")
print(f"   Benign: {(df_sample['is_attack'] == 0).sum():,}")
print(f"   Attack: {(df_sample['is_attack'] == 1).sum():,}")

# ============================================================================
# STEP 2: TIME SERIES FOR SARIMA/GARCH
# ============================================================================
print("\n📈 STEP 2: TIME SERIES MODELS")
print("-" * 50)

# Create proper time series with more data points
df_sample['Timestamp'] = pd.date_range(start='2018-02-14', periods=len(df_sample), freq='S')
df_sample['minute'] = df_sample['Timestamp'].dt.floor('T')

# Aggregate by minute for more data points
minute_data = df_sample.groupby('minute').agg({
    'is_attack': ['sum', 'count']
}).reset_index()
minute_data.columns = ['minute', 'attack_count', 'total_flows']

print(f"✅ Time series: {len(minute_data)} data points (per minute)")

# Split
ts_train_size = int(len(minute_data) * TRAIN_RATIO)
ts_train = minute_data.iloc[:ts_train_size]
ts_test = minute_data.iloc[ts_train_size:]

# --- SARIMA ---
print("\n🔹 Training SARIMA...")
from statsmodels.tsa.arima.model import ARIMA
from sklearn.metrics import mean_squared_error, mean_absolute_error

y_train = ts_train['attack_count'].values
y_test = ts_test['attack_count'].values

try:
    sarima_model = ARIMA(y_train, order=(5, 1, 2))
    sarima_fit = sarima_model.fit()
    sarima_forecast = sarima_fit.forecast(steps=len(y_test))
    sarima_forecast = np.maximum(sarima_forecast, 0)
    
    sarima_rmse = np.sqrt(mean_squared_error(y_test, sarima_forecast))
    sarima_mae = mean_absolute_error(y_test, sarima_forecast)
    
    print(f"   ✅ SARIMA RMSE: {sarima_rmse:.2f}")
    print(f"   ✅ SARIMA MAE: {sarima_mae:.2f}")
    
    joblib.dump(sarima_fit, os.path.join(MODELS_DIR, 'sarima_model.pkl'))
except Exception as e:
    print(f"   ⚠️ SARIMA error: {e}")
    sarima_rmse, sarima_mae = 0, 0

# --- GARCH ---
print("\n🔹 Training GARCH...")
from arch import arch_model

try:
    # Use attack rate for volatility
    attack_rate = ts_train['attack_count'].values / (ts_train['total_flows'].values + 1)
    attack_rate = (attack_rate - attack_rate.mean()) / (attack_rate.std() + 1e-8) * 100
    
    garch = arch_model(attack_rate, vol='Garch', p=1, q=1)
    garch_fit = garch.fit(disp='off')
    
    print(f"   ✅ GARCH Alpha: {garch_fit.params['alpha[1]']:.4f}")
    print(f"   ✅ GARCH Beta: {garch_fit.params['beta[1]']:.4f}")
    
    joblib.dump(garch_fit, os.path.join(MODELS_DIR, 'garch_model.pkl'))
    garch_rmse = "Volatility Modeled"
except Exception as e:
    print(f"   ⚠️ GARCH error: {e}")
    garch_rmse = "N/A"

# ============================================================================
# STEP 3: LSTM CLASSIFICATION (GPU)
# ============================================================================
print("\n🧠 STEP 3: LSTM CLASSIFICATION")
print("-" * 50)

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight

# Features
exclude = ['Timestamp', 'minute', 'Label', 'label', 'is_attack', 'Label_encoded',
           'Flow ID', 'Src IP', 'Dst IP']
features = [c for c in df_sample.columns if c not in exclude and df_sample[c].dtype in ['float64', 'int64', 'float32', 'int32']]

X = df_sample[features].copy()
y = df_sample['is_attack'].values

# Clean
X = X.replace([np.inf, -np.inf], np.nan).fillna(X.median())

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

print(f"✅ Train: {len(X_train):,} | Test: {len(X_test):,}")
print(f"   Train attacks: {y_train.sum():,} ({100*y_train.mean():.1f}%)")
print(f"   Test attacks: {y_test.sum():,} ({100*y_test.mean():.1f}%)")

# Scale
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
joblib.dump(scaler, os.path.join(MODELS_DIR, 'scaler_lstm.pkl'))

# Create sequences
SEQ_LEN = 20

def make_sequences(X, y, seq_len):
    seqs, labs = [], []
    for i in range(len(X) - seq_len):
        seqs.append(X[i:i+seq_len])
        labs.append(y[i+seq_len])
    return np.array(seqs, dtype=np.float32), np.array(labs)

X_train_seq, y_train_seq = make_sequences(X_train_scaled, y_train, SEQ_LEN)
X_test_seq, y_test_seq = make_sequences(X_test_scaled, y_test, SEQ_LEN)

print(f"✅ Sequences: Train={X_train_seq.shape}, Test={X_test_seq.shape}")

# PyTorch
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"✅ Device: {device}")
if torch.cuda.is_available():
    print(f"   GPU: {torch.cuda.get_device_name(0)}")
    torch.cuda.empty_cache()

# LSTM Model
class AttentionLSTM(nn.Module):
    def __init__(self, input_dim, hidden_dim=64, num_layers=2, dropout=0.3):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers, 
                           batch_first=True, bidirectional=True, dropout=dropout)
        self.attention = nn.Linear(hidden_dim * 2, 1)
        self.fc = nn.Sequential(
            nn.Linear(hidden_dim * 2, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 2)
        )
        
    def forward(self, x):
        out, _ = self.lstm(x)
        attn = torch.softmax(self.attention(out), dim=1)
        context = torch.sum(attn * out, dim=1)
        return self.fc(context)

# Handle class imbalance with weighted sampling
class_weights = compute_class_weight('balanced', classes=np.array([0, 1]), y=y_train_seq)
sample_weights = np.array([class_weights[int(y)] for y in y_train_seq])
sampler = WeightedRandomSampler(sample_weights, len(sample_weights), replacement=True)

# Data loaders
BATCH = 128
train_ds = TensorDataset(torch.from_numpy(X_train_seq), torch.LongTensor(y_train_seq))
test_ds = TensorDataset(torch.from_numpy(X_test_seq), torch.LongTensor(y_test_seq))

train_loader = DataLoader(train_ds, batch_size=BATCH, sampler=sampler)
test_loader = DataLoader(test_ds, batch_size=BATCH)

# Model
model = AttentionLSTM(X_train_seq.shape[2], hidden_dim=64, num_layers=2).to(device)
print(f"✅ Model params: {sum(p.numel() for p in model.parameters()):,}")

# Loss with class weights
weight_tensor = torch.FloatTensor(class_weights).to(device)
criterion = nn.CrossEntropyLoss(weight=weight_tensor)
optimizer = optim.Adam(model.parameters(), lr=0.001)
scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', patience=3, factor=0.5)

# Training
EPOCHS = 30
best_f1 = 0

print(f"\n🏋️ Training for {EPOCHS} epochs...")
print("-" * 60)

for epoch in range(EPOCHS):
    model.train()
    train_loss = 0
    train_preds, train_labels = [], []
    
    for X_batch, y_batch in train_loader:
        X_batch, y_batch = X_batch.to(device), y_batch.to(device)
        
        optimizer.zero_grad()
        out = model(X_batch)
        loss = criterion(out, y_batch)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        
        train_loss += loss.item()
        train_preds.extend(out.argmax(1).cpu().numpy())
        train_labels.extend(y_batch.cpu().numpy())
    
    # Validation
    model.eval()
    val_preds, val_labels, val_probs = [], [], []
    
    with torch.no_grad():
        for X_batch, y_batch in test_loader:
            X_batch = X_batch.to(device)
            out = model(X_batch)
            probs = torch.softmax(out, dim=1)
            
            val_preds.extend(out.argmax(1).cpu().numpy())
            val_labels.extend(y_batch.numpy())
            val_probs.extend(probs[:, 1].cpu().numpy())
    
    # Metrics
    from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
    
    train_acc = accuracy_score(train_labels, train_preds)
    val_acc = accuracy_score(val_labels, val_preds)
    val_f1 = f1_score(val_labels, val_preds)
    val_prec = precision_score(val_labels, val_preds, zero_division=0)
    val_rec = recall_score(val_labels, val_preds, zero_division=0)
    
    scheduler.step(train_loss / len(train_loader))
    
    if val_f1 > best_f1:
        best_f1 = val_f1
        torch.save(model.state_dict(), os.path.join(MODELS_DIR, 'lstm_best.pth'))
    
    if (epoch + 1) % 5 == 0 or epoch == 0:
        print(f"Epoch {epoch+1:2d}/{EPOCHS} | Loss: {train_loss/len(train_loader):.4f} | "
              f"Train: {train_acc*100:.1f}% | Val: {val_acc*100:.1f}% | "
              f"F1: {val_f1:.3f} | Prec: {val_prec:.3f} | Rec: {val_rec:.3f}")

print("-" * 60)

# ============================================================================
# STEP 4: FINAL EVALUATION
# ============================================================================
print("\n📊 FINAL EVALUATION")
print("-" * 50)

from sklearn.metrics import confusion_matrix, classification_report, roc_auc_score

# Load best model
model.load_state_dict(torch.load(os.path.join(MODELS_DIR, 'lstm_best.pth')))
model.eval()

all_preds, all_labels, all_probs = [], [], []
with torch.no_grad():
    for X_batch, y_batch in test_loader:
        X_batch = X_batch.to(device)
        out = model(X_batch)
        probs = torch.softmax(out, dim=1)
        
        all_preds.extend(out.argmax(1).cpu().numpy())
        all_labels.extend(y_batch.numpy())
        all_probs.extend(probs[:, 1].cpu().numpy())

all_preds = np.array(all_preds)
all_labels = np.array(all_labels)
all_probs = np.array(all_probs)

# Metrics
accuracy = accuracy_score(all_labels, all_preds) * 100
precision = precision_score(all_labels, all_preds)
recall = recall_score(all_labels, all_preds)
f1 = f1_score(all_labels, all_preds)
auc = roc_auc_score(all_labels, all_probs)

cm = confusion_matrix(all_labels, all_preds)
tn, fp, fn, tp = cm.ravel()
fpr = fp / (fp + tn) * 100
fnr = fn / (fn + tp) * 100

print(f"\n🎯 LSTM RESULTS:")
print(f"   ✅ Accuracy:  {accuracy:.2f}%")
print(f"   ✅ Precision: {precision:.4f}")
print(f"   ✅ Recall:    {recall:.4f}")
print(f"   ✅ F1 Score:  {f1:.4f}")
print(f"   ✅ ROC AUC:   {auc:.4f}")

print(f"\n   Confusion Matrix:")
print(f"   {'':12} Predicted")
print(f"   {'':12} Benign  Attack")
print(f"   Benign    {tn:7d}  {fp:6d}")
print(f"   Attack    {fn:7d}  {tp:6d}")

print(f"\n   False Positive Rate: {fpr:.2f}%")
print(f"   False Negative Rate: {fnr:.2f}%")

# ============================================================================
# SUMMARY
# ============================================================================
print("\n" + "=" * 70)
print("🏆 MODEL COMPARISON SUMMARY")
print("=" * 70)

print(f"""
┌───────────────────────────────────────────────────────────────┐
│                    FINAL RESULTS                              │
├──────────┬────────────┬───────────────────────────────────────┤
│ Model    │ Type       │ Performance                           │
├──────────┼────────────┼───────────────────────────────────────┤
│ SARIMA   │ Linear     │ RMSE: {sarima_rmse:.2f}, MAE: {sarima_mae:.2f}            │
├──────────┼────────────┼───────────────────────────────────────┤
│ GARCH    │ Non-Linear │ {garch_rmse}                          │
├──────────┼────────────┼───────────────────────────────────────┤
│ LSTM     │ Deep Learn │ Acc: {accuracy:.2f}%, F1: {f1:.4f}, AUC: {auc:.4f}  │
└──────────┴────────────┴───────────────────────────────────────┘
""")

# Save results
import json
results = {
    'SARIMA': {'RMSE': float(sarima_rmse), 'MAE': float(sarima_mae)},
    'GARCH': {'status': str(garch_rmse)},
    'LSTM': {
        'Accuracy': float(accuracy),
        'Precision': float(precision),
        'Recall': float(recall),
        'F1_Score': float(f1),
        'ROC_AUC': float(auc),
        'False_Positive_Rate': float(fpr),
        'False_Negative_Rate': float(fnr),
        'True_Positives': int(tp),
        'True_Negatives': int(tn),
        'False_Positives': int(fp),
        'False_Negatives': int(fn)
    }
}

with open(os.path.join(RESULTS_DIR, 'model_results.json'), 'w') as f:
    json.dump(results, f, indent=4)

torch.save(model.state_dict(), os.path.join(MODELS_DIR, 'lstm_final.pth'))

print(f"📁 Models saved: {MODELS_DIR}")
print(f"   - sarima_model.pkl")
print(f"   - garch_model.pkl")
print(f"   - lstm_best.pth")
print(f"   - lstm_final.pth")

print("\n✅ TRAINING COMPLETE!")
print("=" * 70)
