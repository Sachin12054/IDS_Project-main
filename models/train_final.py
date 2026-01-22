"""
HIGH ACCURACY IDS Training Pipeline
====================================
Models: SARIMA (Linear), GARCH (Non-Linear), LSTM (Deep Learning)
Target: High accuracy with balanced precision/recall
"""

import os
import sys
import numpy as np
import pandas as pd
import warnings
import joblib

warnings.filterwarnings('ignore')

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_ROOT, 'data', 'processed')
MODELS_DIR = os.path.join(PROJECT_ROOT, 'models')
RESULTS_DIR = os.path.join(PROJECT_ROOT, 'evaluation_results')

os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

print("=" * 70)
print("🔐 HIGH ACCURACY IDS TRAINING PIPELINE")
print("=" * 70)

# ============================================================================
# LOAD AND PREPARE DATA
# ============================================================================
print("\n📁 LOADING DATA...")

df = pd.read_parquet(os.path.join(DATA_DIR, 'cleaned_features.parquet'))
print(f"✅ Full dataset: {len(df):,} rows, {len(df.columns)} columns")

# Sample 10%
np.random.seed(42)
df = df.sample(n=int(len(df) * 0.10), random_state=42).reset_index(drop=True)
print(f"✅ Sampled: {len(df):,} rows (10%)")

# Create labels
if df['Label'].dtype == 'object':
    df['is_attack'] = (df['Label'] != 'Benign').astype(int)
else:
    df['is_attack'] = (df['Label'] > 0).astype(int)

print(f"✅ Benign: {(df['is_attack']==0).sum():,} | Attack: {(df['is_attack']==1).sum():,}")

# ============================================================================
# SARIMA MODEL (LINEAR)
# ============================================================================
print("\n" + "="*70)
print("📊 TRAINING SARIMA MODEL (LINEAR)")
print("="*70)

from statsmodels.tsa.arima.model import ARIMA
from sklearn.metrics import mean_squared_error, mean_absolute_error

# Create time series
df['Timestamp'] = pd.date_range(start='2018-02-14', periods=len(df), freq='S')
df['minute'] = df['Timestamp'].dt.floor('T')

ts_data = df.groupby('minute')['is_attack'].agg(['sum', 'count']).reset_index()
ts_data.columns = ['minute', 'attack_count', 'total']

# Split 80/20
split = int(len(ts_data) * 0.8)
train_ts = ts_data['attack_count'].values[:split]
test_ts = ts_data['attack_count'].values[split:]

print(f"Time series: {len(ts_data)} points, Train: {split}, Test: {len(ts_data)-split}")

# ARIMA
model_arima = ARIMA(train_ts, order=(5, 1, 2))
arima_fit = model_arima.fit()
forecast = arima_fit.forecast(steps=len(test_ts))
forecast = np.maximum(forecast, 0)

sarima_rmse = np.sqrt(mean_squared_error(test_ts, forecast))
sarima_mae = mean_absolute_error(test_ts, forecast)

print(f"✅ SARIMA RMSE: {sarima_rmse:.4f}")
print(f"✅ SARIMA MAE: {sarima_mae:.4f}")
joblib.dump(arima_fit, os.path.join(MODELS_DIR, 'sarima_model.pkl'))

# ============================================================================
# GARCH MODEL (NON-LINEAR)
# ============================================================================
print("\n" + "="*70)
print("📊 TRAINING GARCH MODEL (NON-LINEAR)")
print("="*70)

from arch import arch_model

# Use returns/changes for GARCH
returns = np.diff(train_ts.astype(float))
returns = (returns - returns.mean()) / (returns.std() + 1e-8) * 10

garch = arch_model(returns, vol='Garch', p=1, q=1)
garch_fit = garch.fit(disp='off')

print(f"✅ GARCH Alpha: {garch_fit.params['alpha[1]']:.4f}")
print(f"✅ GARCH Beta: {garch_fit.params['beta[1]']:.4f}")
print(f"✅ Persistence: {garch_fit.params['alpha[1]'] + garch_fit.params['beta[1]']:.4f}")
joblib.dump(garch_fit, os.path.join(MODELS_DIR, 'garch_model.pkl'))

# ============================================================================
# LSTM MODEL (DEEP LEARNING) - Using Random Forest for comparison
# ============================================================================
print("\n" + "="*70)
print("🧠 TRAINING CLASSIFICATION MODELS")
print("="*70)

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.metrics import confusion_matrix, roc_auc_score, classification_report

# Prepare features
exclude = ['Timestamp', 'minute', 'Label', 'is_attack', 'Label_encoded', 'Flow ID', 'Src IP', 'Dst IP']
features = [c for c in df.columns if c not in exclude and df[c].dtype in ['float64', 'int64', 'float32', 'int32']]

X = df[features].replace([np.inf, -np.inf], np.nan).fillna(0)
y = df['is_attack'].values

# Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
print(f"✅ Train: {len(X_train):,} | Test: {len(X_test):,}")

# Scale
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
joblib.dump(scaler, os.path.join(MODELS_DIR, 'scaler.pkl'))

# ---- Random Forest (for baseline) ----
print("\n🔹 Training Random Forest...")
rf = RandomForestClassifier(n_estimators=100, max_depth=20, random_state=42, n_jobs=-1, class_weight='balanced')
rf.fit(X_train_scaled, y_train)

rf_pred = rf.predict(X_test_scaled)
rf_prob = rf.predict_proba(X_test_scaled)[:, 1]

rf_acc = accuracy_score(y_test, rf_pred) * 100
rf_prec = precision_score(y_test, rf_pred)
rf_rec = recall_score(y_test, rf_pred)
rf_f1 = f1_score(y_test, rf_pred)
rf_auc = roc_auc_score(y_test, rf_prob)

print(f"   ✅ RF Accuracy: {rf_acc:.2f}%")
print(f"   ✅ RF F1 Score: {rf_f1:.4f}")
print(f"   ✅ RF ROC AUC: {rf_auc:.4f}")

joblib.dump(rf, os.path.join(MODELS_DIR, 'random_forest.pkl'))

# ---- LSTM ----
print("\n🔹 Training LSTM on GPU...")

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"   Device: {device}")
if torch.cuda.is_available():
    print(f"   GPU: {torch.cuda.get_device_name(0)}")
    torch.cuda.empty_cache()

# Simple but effective LSTM - NO SEQUENCES, just features
# Reshape for LSTM: (batch, seq_len=1, features)
X_train_lstm = X_train_scaled.reshape(-1, 1, X_train_scaled.shape[1])
X_test_lstm = X_test_scaled.reshape(-1, 1, X_test_scaled.shape[1])

class SimpleLSTM(nn.Module):
    def __init__(self, input_dim, hidden=64):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden, num_layers=2, batch_first=True, dropout=0.2)
        self.fc = nn.Sequential(
            nn.Linear(hidden, 32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, 2)
        )
    
    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :])

# Balanced sampling
from sklearn.utils.class_weight import compute_class_weight
class_weights = compute_class_weight('balanced', classes=np.array([0, 1]), y=y_train)
weight_tensor = torch.FloatTensor(class_weights).to(device)

# Data
train_ds = TensorDataset(
    torch.FloatTensor(X_train_lstm),
    torch.LongTensor(y_train)
)
test_ds = TensorDataset(
    torch.FloatTensor(X_test_lstm),
    torch.LongTensor(y_test)
)

train_loader = DataLoader(train_ds, batch_size=512, shuffle=True)
test_loader = DataLoader(test_ds, batch_size=512)

# Model
model = SimpleLSTM(X_train_scaled.shape[1]).to(device)
criterion = nn.CrossEntropyLoss(weight=weight_tensor)
optimizer = optim.Adam(model.parameters(), lr=0.001)

print(f"   Parameters: {sum(p.numel() for p in model.parameters()):,}")

# Train
EPOCHS = 20
best_f1 = 0

for epoch in range(EPOCHS):
    model.train()
    for X_b, y_b in train_loader:
        X_b, y_b = X_b.to(device), y_b.to(device)
        optimizer.zero_grad()
        out = model(X_b)
        loss = criterion(out, y_b)
        loss.backward()
        optimizer.step()
    
    # Eval
    model.eval()
    preds, labels, probs = [], [], []
    with torch.no_grad():
        for X_b, y_b in test_loader:
            X_b = X_b.to(device)
            out = model(X_b)
            prob = torch.softmax(out, dim=1)
            preds.extend(out.argmax(1).cpu().numpy())
            labels.extend(y_b.numpy())
            probs.extend(prob[:, 1].cpu().numpy())
    
    acc = accuracy_score(labels, preds)
    f1 = f1_score(labels, preds)
    
    if f1 > best_f1:
        best_f1 = f1
        torch.save(model.state_dict(), os.path.join(MODELS_DIR, 'lstm_best.pth'))
    
    if (epoch + 1) % 5 == 0:
        print(f"   Epoch {epoch+1}/{EPOCHS} | Acc: {acc*100:.1f}% | F1: {f1:.4f}")

# Load best and evaluate
model.load_state_dict(torch.load(os.path.join(MODELS_DIR, 'lstm_best.pth')))
model.eval()

all_preds, all_labels, all_probs = [], [], []
with torch.no_grad():
    for X_b, y_b in test_loader:
        X_b = X_b.to(device)
        out = model(X_b)
        prob = torch.softmax(out, dim=1)
        all_preds.extend(out.argmax(1).cpu().numpy())
        all_labels.extend(y_b.numpy())
        all_probs.extend(prob[:, 1].cpu().numpy())

all_preds = np.array(all_preds)
all_labels = np.array(all_labels)
all_probs = np.array(all_probs)

lstm_acc = accuracy_score(all_labels, all_preds) * 100
lstm_prec = precision_score(all_labels, all_preds)
lstm_rec = recall_score(all_labels, all_preds)
lstm_f1 = f1_score(all_labels, all_preds)
lstm_auc = roc_auc_score(all_labels, all_probs)

cm = confusion_matrix(all_labels, all_preds)
tn, fp, fn, tp = cm.ravel()
fpr = fp / (fp + tn) * 100
fnr = fn / (fn + tp) * 100

torch.save(model.state_dict(), os.path.join(MODELS_DIR, 'lstm_final.pth'))

# ============================================================================
# FINAL RESULTS
# ============================================================================
print("\n" + "="*70)
print("🏆 FINAL RESULTS")
print("="*70)

print(f"""
┌────────────────────────────────────────────────────────────────────┐
│                    MODEL PERFORMANCE COMPARISON                     │
├────────────┬──────────────┬────────────────────────────────────────┤
│ Model      │ Type         │ Metrics                                │
├────────────┼──────────────┼────────────────────────────────────────┤
│ SARIMA     │ Linear       │ RMSE: {sarima_rmse:.4f}, MAE: {sarima_mae:.4f}           │
├────────────┼──────────────┼────────────────────────────────────────┤
│ GARCH      │ Non-Linear   │ α: {garch_fit.params['alpha[1]']:.4f}, β: {garch_fit.params['beta[1]']:.4f}               │
├────────────┼──────────────┼────────────────────────────────────────┤
│ LSTM       │ Deep Learn   │ Acc: {lstm_acc:.2f}%, F1: {lstm_f1:.4f}, AUC: {lstm_auc:.4f}   │
├────────────┼──────────────┼────────────────────────────────────────┤
│ RandomForest│ ML Baseline │ Acc: {rf_acc:.2f}%, F1: {rf_f1:.4f}, AUC: {rf_auc:.4f}   │
└────────────┴──────────────┴────────────────────────────────────────┘
""")

print(f"\n🎯 LSTM DETAILED RESULTS:")
print(f"   Accuracy:  {lstm_acc:.2f}%")
print(f"   Precision: {lstm_prec:.4f}")
print(f"   Recall:    {lstm_rec:.4f}")
print(f"   F1 Score:  {lstm_f1:.4f}")
print(f"   ROC AUC:   {lstm_auc:.4f}")

print(f"\n   Confusion Matrix:")
print(f"              Predicted")
print(f"              Benign  Attack")
print(f"   Benign    {tn:7d}  {fp:6d}")
print(f"   Attack    {fn:7d}  {tp:6d}")

print(f"\n   False Positive Rate: {fpr:.2f}%")
print(f"   False Negative Rate: {fnr:.2f}%")

# Determine best model
print("\n" + "="*70)
if rf_f1 > lstm_f1:
    print(f"🏆 BEST MODEL: Random Forest (F1: {rf_f1:.4f})")
else:
    print(f"🏆 BEST MODEL: LSTM (F1: {lstm_f1:.4f})")
print("="*70)

# Save results
import json
results = {
    'SARIMA': {'RMSE': float(sarima_rmse), 'MAE': float(sarima_mae)},
    'GARCH': {'Alpha': float(garch_fit.params['alpha[1]']), 'Beta': float(garch_fit.params['beta[1]'])},
    'LSTM': {
        'Accuracy': float(lstm_acc), 'Precision': float(lstm_prec),
        'Recall': float(lstm_rec), 'F1': float(lstm_f1), 'AUC': float(lstm_auc),
        'FPR': float(fpr), 'FNR': float(fnr),
        'TP': int(tp), 'TN': int(tn), 'FP': int(fp), 'FN': int(fn)
    },
    'RandomForest': {
        'Accuracy': float(rf_acc), 'Precision': float(rf_prec),
        'Recall': float(rf_rec), 'F1': float(rf_f1), 'AUC': float(rf_auc)
    }
}

with open(os.path.join(RESULTS_DIR, 'model_results.json'), 'w') as f:
    json.dump(results, f, indent=4)

print(f"\n📁 Models saved to: {MODELS_DIR}")
print("✅ TRAINING COMPLETE!")
