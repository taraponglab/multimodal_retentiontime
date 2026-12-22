# STEP 9 - FINAL MODEL TRAINING (Google Colab)
# 3 Methods x 5 Seeds x 5 Models = 75 experiments
# Test set is NOT loaded or used in this script.

import os, sys, json, time, math, random, traceback
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
import joblib
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.svm import SVR
from xgboost import XGBRegressor

# =========================
# 1. CONFIGURATION
# =========================
PROJECT_DIR = Path('/content/drive/MyDrive/QSRR_Project')
LATENT_ROOT = PROJECT_DIR / 'QSRR_Latent_Results_EndToEnd/final_model/latent_vectors'
HSEARCH_ROOT = PROJECT_DIR / 'QSRR_Model_Results/NEW_MODEL_HSEARCH'
OUTPUT_ROOT = PROJECT_DIR / 'QSRR_Model_Results/STEP9_FINAL_MODELS'

METHODS = ['Random', 'Scaffold', 'MaxMin']
SEEDS = [1, 2, 3, 4, 5]
MODELS = ['RF', 'SVR', 'GBR', 'XGB', 'M2']
LATENT_DIM = 256
LATENT_COLUMNS = [f'Latent_{i:04d}' for i in range(1, LATENT_DIM + 1)]
CSV_ENCODING = 'utf-8-sig'
FORCE_RERUN = False
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
TOTAL_EXPERIMENTS = len(METHODS) * len(SEEDS) * len(MODELS)

RF_PARAMS = dict(n_estimators=100, max_depth=None, min_samples_split=2,
                 min_samples_leaf=1, random_state=42, n_jobs=-1)
SVR_PARAMS = dict(kernel='rbf', C=1.0, epsilon=0.1, gamma='scale')
GBR_PARAMS = dict(n_estimators=100, learning_rate=0.3, max_depth=3,
                  min_samples_split=2, random_state=42)
XGB_PARAMS = dict(n_estimators=100, learning_rate=0.3, max_depth=6,
                  min_child_weight=1, objective='reg:squarederror',
                  random_state=42, n_jobs=-1, tree_method='hist')

M2_BATCH_SIZE = 1024
M2_LR = 0.001
M2_WEIGHT_DECAY = 1e-5
M2_EPOCHS = 20
M2_DROPOUT = 0.10
M2_GRAD_CLIP = 5.0
CHECKPOINT_EVERY_EPOCH = True

OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
STATUS_FILE = OUTPUT_ROOT / 'training_status.csv'
SUMMARY_FILE = OUTPUT_ROOT / 'final_model_summary.csv'
HDIM_SUMMARY_FILE = OUTPUT_ROOT / 'm2_hdim_summary.csv'
ERROR_FILE = OUTPUT_ROOT / 'error_log.csv'
FINAL_STATUS_FILE = OUTPUT_ROOT / 'STEP9_STATUS.json'

# =========================
# 2. UTILITY FUNCTIONS
# =========================
def stamp():
    return datetime.now().isoformat(timespec='seconds')


def seconds_to_hms(seconds):
    seconds = max(0, int(seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f'{h:02d}:{m:02d}:{s:02d}'


def save_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=str), encoding='utf-8')
    tmp.replace(path)


def save_rows(rows, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False, encoding=CSV_ENCODING)


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_file(method, seed):
    return LATENT_ROOT / method / f'seed_{seed}' / 'train_latent.csv'


def output_dir(model_name, method, seed):
    return OUTPUT_ROOT / method / f'seed_{seed}' / model_name


def artifact_path(model_name, method, seed):
    name = 'model.pt' if model_name == 'M2' else 'model.joblib'
    return output_dir(model_name, method, seed) / name


def completed_path(model_name, method, seed):
    return output_dir(model_name, method, seed) / 'COMPLETED.json'


def error_path(model_name, method, seed):
    return output_dir(model_name, method, seed) / 'ERROR.json'


def checkpoint_path(method, seed):
    return output_dir('M2', method, seed) / 'checkpoint.pt'


def history_path(method, seed):
    return output_dir('M2', method, seed) / 'training_history.csv'


def hdim_path(method, seed):
    return HSEARCH_ROOT / 'M2_H_SEARCH' / method / f'seed_{seed}' / 'selected_h.json'

# =========================
# 3. DATA VALIDATION
# =========================
def load_training_data(method, seed):
    path = train_file(method, seed)
    if not path.exists():
        raise FileNotFoundError(f'Missing training file: {path}')

    df = pd.read_csv(path, encoding=CSV_ENCODING)
    required = ['Original_Row_ID', *LATENT_COLUMNS, 'RT']
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f'Missing required columns: {missing}')
    if df.empty:
        raise ValueError('Training dataset is empty')
    if df['Original_Row_ID'].isna().any():
        raise ValueError('Original_Row_ID contains missing values')
    if df['Original_Row_ID'].duplicated().any():
        raise ValueError('Original_Row_ID contains duplicates')

    X = df[LATENT_COLUMNS].apply(pd.to_numeric, errors='coerce').to_numpy(dtype=np.float32)
    y = pd.to_numeric(df['RT'], errors='coerce').to_numpy(dtype=np.float32)
    if not np.isfinite(X).all():
        raise ValueError('Latent features contain NaN or non-finite values')
    if not np.isfinite(y).all():
        raise ValueError('RT contains NaN or non-finite values')
    if X.shape[1] != LATENT_DIM:
        raise ValueError(f'Expected {LATENT_DIM} latent features, got {X.shape[1]}')
    return X, y, path


def load_selected_hdim(method, seed):
    path = hdim_path(method, seed)
    if not path.exists():
        raise FileNotFoundError(f'Missing selected_h.json: {path}')
    record = json.loads(path.read_text(encoding='utf-8'))
    if 'selected_h_dim' not in record:
        raise KeyError(f'selected_h_dim not found in {path}')
    if record.get('test_set_used_for_selection', False) is True:
        raise ValueError(f'Test set was used for h_dim selection according to {path}')
    h_dim = int(record['selected_h_dim'])
    if h_dim not in (64, 128, 256):
        raise ValueError(f'Invalid selected_h_dim={h_dim}; expected 64, 128, or 256')
    return h_dim, path

# =========================
# 4. M2 MODEL
# =========================
class M2(nn.Module):
    def __init__(self, h_dim):
        super().__init__()
        self.h_dim = int(h_dim)
        self.backbone = nn.Sequential(
            nn.Linear(LATENT_DIM, 256), nn.GELU(), nn.Dropout(M2_DROPOUT),
            nn.Linear(256, 128), nn.GELU(), nn.Dropout(M2_DROPOUT),
            nn.Linear(128, self.h_dim), nn.GELU()
        )
        self.a = nn.Linear(self.h_dim, self.h_dim)
        self.b = nn.Linear(self.h_dim, self.h_dim)
        self.fusion = nn.Sequential(
            nn.Linear(self.h_dim * 2, self.h_dim), nn.GELU(), nn.Dropout(M2_DROPOUT)
        )
        self.head = nn.Linear(self.h_dim, 1)

    def forward(self, x):
        z = self.backbone(x)
        interaction = self.a(z) * self.b(z)
        fused = self.fusion(torch.cat([z, interaction], dim=1))
        return self.head(fused).squeeze(1)


def train_m2(X, y, h_dim, method, seed, od, status_rows):
    seed_all(2026 + seed)
    model = M2(h_dim).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=M2_LR, weight_decay=M2_WEIGHT_DECAY)
    loss_fn = nn.MSELoss()
    dataset = TensorDataset(torch.tensor(X, dtype=torch.float32), torch.tensor(y, dtype=torch.float32))
    loader = DataLoader(dataset, batch_size=M2_BATCH_SIZE, shuffle=True, pin_memory=(DEVICE.type == 'cuda'))

    ckpt = checkpoint_path(method, seed)
    start_epoch = 1
    history = []
    if ckpt.exists() and not FORCE_RERUN:
        checkpoint = torch.load(ckpt, map_location=DEVICE, weights_only=False)
        if checkpoint.get('h_dim') == h_dim and checkpoint.get('input_dim') == LATENT_DIM:
            try:
                model.load_state_dict(checkpoint['model_state_dict'], strict=True)
                optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
                start_epoch = int(checkpoint['epoch']) + 1
                history = checkpoint.get('history', [])
                print(f'    [M2 RESUME] {method}/seed_{seed} from epoch {start_epoch} | h_dim={h_dim}')
            except Exception as exc:
                print(f'    [M2 RESUME RESET] incompatible checkpoint ignored: {exc}')

    for epoch in range(start_epoch, M2_EPOCHS + 1):
        model.train()
        total_loss, total_count = 0.0, 0
        for xb, yb in loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(xb), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), M2_GRAD_CLIP)
            optimizer.step()
            total_loss += float(loss.item()) * len(xb)
            total_count += len(xb)

        mse = total_loss / max(total_count, 1)
        rmse = math.sqrt(max(mse, 0.0))
        history.append({'epoch': epoch, 'train_mse': mse, 'train_rmse': rmse})
        pd.DataFrame(history).to_csv(history_path(method, seed), index=False, encoding=CSV_ENCODING)

        if CHECKPOINT_EVERY_EPOCH:
            save_checkpoint = {
                'epoch': epoch,
                'input_dim': LATENT_DIM,
                'h_dim': h_dim,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'history': history,
                'method': method,
                'seed': seed,
            }
            torch.save(save_checkpoint, ckpt)
        print(f'    M2 epoch {epoch}/{M2_EPOCHS} | RMSE={rmse:.6f}')

    return model, history

# =========================
# 5. ARTIFACT VERIFICATION
# =========================
def verify_artifact(model_name, method, seed, expected_h_dim=None):
    path = artifact_path(model_name, method, seed)
    if not path.exists() or path.stat().st_size == 0:
        return False, 'Artifact missing or empty'
    try:
        if model_name == 'M2':
            ck = torch.load(path, map_location='cpu', weights_only=False)
            if not isinstance(ck, dict) or 'model_state_dict' not in ck:
                return False, 'Invalid M2 checkpoint structure'
            if ck.get('input_dim') != LATENT_DIM:
                return False, 'M2 input_dim mismatch'
            if expected_h_dim is not None and int(ck.get('h_dim', -1)) != int(expected_h_dim):
                return False, 'M2 h_dim mismatch'
            model = M2(int(ck['h_dim']))
            model.load_state_dict(ck['model_state_dict'], strict=True)
        else:
            obj = joblib.load(path)
            if not hasattr(obj, 'predict'):
                return False, 'Loaded object has no predict method'
        return True, 'OK'
    except Exception as exc:
        return False, repr(exc)


def is_completed(model_name, method, seed):
    if FORCE_RERUN:
        return False
    marker = completed_path(model_name, method, seed)
    if not marker.exists():
        return False
    expected_h = None
    if model_name == 'M2':
        try:
            expected_h, _ = load_selected_hdim(method, seed)
        except Exception:
            return False
    ok, _ = verify_artifact(model_name, method, seed, expected_h)
    return ok

def write_hdim_summary():
    rows = []
    for method in METHODS:
        for seed in SEEDS:
            selected_path = hdim_path(method, seed)
            row = {
                'model': 'M2', 'method': method, 'seed': int(seed),
                'selected_h_dim': None, 'artifact_h_dim': None,
                'h_dim_match': False, 'selection_file': str(selected_path),
                'selection_test_set_used': None, 'artifact_exists': False,
                'status': 'MISSING'
            }
            try:
                selected, _ = load_selected_hdim(method, seed)
                record = json.loads(selected_path.read_text(encoding='utf-8'))
                row['selected_h_dim'] = int(selected)
                row['selection_test_set_used'] = bool(record.get('test_set_used_for_selection', False))
                artifact = artifact_path('M2', method, seed)
                row['artifact_exists'] = bool(artifact.exists())
                if artifact.exists():
                    ck = torch.load(artifact, map_location='cpu', weights_only=False)
                    row['artifact_h_dim'] = int(ck.get('h_dim', -1))
                    row['h_dim_match'] = row['selected_h_dim'] == row['artifact_h_dim']
                row['status'] = 'OK' if row['h_dim_match'] and row['selection_test_set_used'] is False else 'CHECK'
            except Exception as exc:
                row['status'] = f'ERROR: {type(exc).__name__}: {exc}'
            rows.append(row)
    save_rows(rows, HDIM_SUMMARY_FILE)


# =========================
# 6. MAIN TRAINING LOOP
# =========================
def main():
    status_rows, summary_rows, error_rows = [], [], []
    completed_count = 0
    failed_count = 0
    global_start = time.time()

    print('=' * 100)
    print('STEP 9 - FINAL MODEL TRAINING')
    print(f'Device: {DEVICE}')
    print(f'Expected experiments: {TOTAL_EXPERIMENTS}')
    print('Test set used: NO')
    print('Cross-validation folds: NONE')
    print(f'h_dim summary: {HDIM_SUMMARY_FILE}')
    print('=' * 100)

    for method in METHODS:
        for seed in SEEDS:
            try:
                X, y, source_path = load_training_data(method, seed)
                print(f'\n[DATA] {method}/seed_{seed} | samples={len(X):,} | shape={X.shape}')
            except Exception as exc:
                message = repr(exc)
                error_rows.append({'time': stamp(), 'model': 'ALL', 'method': method,
                                   'seed': seed, 'error': message})
                for model_name in MODELS:
                    od = output_dir(model_name, method, seed)
                    od.mkdir(parents=True, exist_ok=True)
                    save_json(error_path(model_name, method, seed), {
                        'status': 'FAILED', 'model': model_name, 'method': method,
                        'seed': seed, 'error': message, 'traceback': traceback.format_exc()
                    })
                    status_rows.append({'time': stamp(), 'model': model_name,
                                       'method': method, 'seed': seed, 'status': 'FAILED',
                                       'reason': 'DATA_ERROR'})
                    failed_count += 1
                save_rows(status_rows, STATUS_FILE)
                save_rows(error_rows, ERROR_FILE)
                print(f'[DATA ERROR] {method}/seed_{seed}: {exc}')
                continue

            for model_name in MODELS:
                current_done = completed_count + failed_count
                percent = 100.0 * current_done / TOTAL_EXPERIMENTS
                elapsed = time.time() - global_start
                rate = current_done / elapsed if elapsed > 0 else 0
                eta = (TOTAL_EXPERIMENTS - current_done) / rate if rate > 0 else 0
                print('\n' + '-' * 90)
                print(f'[PROGRESS] {current_done + 1}/{TOTAL_EXPERIMENTS} ({percent:.2f}%)')
                print(f'Model: {model_name} | Method: {method} | Seed: {seed} | Fold: N/A')
                print(f'Elapsed: {seconds_to_hms(elapsed)} | ETA: {seconds_to_hms(eta)}')

                if is_completed(model_name, method, seed):
                    completed_count += 1
                    status_rows.append({'time': stamp(), 'model': model_name, 'method': method,
                                        'seed': seed, 'status': 'SKIPPED_COMPLETED'})
                    save_rows(status_rows, STATUS_FILE)
                    print('[SKIP] Verified completed artifact')
                    continue

                t0 = time.time()
                od = output_dir(model_name, method, seed)
                od.mkdir(parents=True, exist_ok=True)
                try:
                    if model_name == 'M2':
                        h_dim, h_source = load_selected_hdim(method, seed)
                        model, history = train_m2(X, y, h_dim, method, seed, od, status_rows)
                        artifact = artifact_path(model_name, method, seed)
                        torch.save({
                            'model_state_dict': model.state_dict(),
                            'input_dim': LATENT_DIM,
                            'h_dim': h_dim,
                            'architecture': 'M2_backbone_interaction_fusion_head',
                            'dropout': M2_DROPOUT,
                            'training': {'batch_size': M2_BATCH_SIZE, 'learning_rate': M2_LR,
                                         'weight_decay': M2_WEIGHT_DECAY, 'epochs': M2_EPOCHS,
                                         'gradient_clip': M2_GRAD_CLIP},
                            'method': method, 'seed': seed, 'h_dim_source': str(h_source)
                        }, artifact)
                        config = {'model': model_name, 'h_dim': h_dim,
                                  'h_dim_source': str(h_source), 'training_samples': len(X)}
                    else:
                        classes = {'RF': RandomForestRegressor, 'SVR': SVR,
                                   'GBR': GradientBoostingRegressor, 'XGB': XGBRegressor}
                        params = {'RF': RF_PARAMS, 'SVR': SVR_PARAMS,
                                  'GBR': GBR_PARAMS, 'XGB': XGB_PARAMS}[model_name]
                        model = classes[model_name](**params)
                        model.fit(X, y)
                        artifact = artifact_path(model_name, method, seed)
                        joblib.dump(model, artifact)
                        config = {'model': model_name, 'parameters': params,
                                  'training_samples': len(X)}

                    expected_h = config.get('h_dim') if model_name == 'M2' else None
                    ok, reason = verify_artifact(model_name, method, seed, expected_h)
                    if not ok:
                        raise RuntimeError(f'Artifact verification failed: {reason}')

                    save_json(od / 'config.json', {
                        **config, 'method': method, 'seed': seed,
                        'latent_dim': LATENT_DIM, 'source_training_file': str(source_path),
                        'test_set_used': False, 'completed_at': stamp()
                    })
                    save_json(completed_path(model_name, method, seed), {
                        'status': 'COMPLETED', 'time': stamp(), 'artifact': str(artifact),
                        'method': method, 'seed': seed, 'model': model_name
                    })
                    if model_name == 'M2' and checkpoint_path(method, seed).exists():
                        checkpoint_path(method, seed).unlink()

                    duration = time.time() - t0
                    completed_count += 1
                    status_rows.append({'time': stamp(), 'model': model_name, 'method': method,
                                        'seed': seed, 'status': 'COMPLETED', 'seconds': duration})
                    summary_rows.append({'model': model_name, 'method': method, 'seed': seed,
                                         'samples': len(X), 'seconds': duration})
                    save_rows(status_rows, STATUS_FILE)
                    save_rows(summary_rows, SUMMARY_FILE)
                    write_hdim_summary()
                    save_rows(error_rows, ERROR_FILE)
                    print(f'[COMPLETED] {model_name} | {method} | seed_{seed}')

                except Exception as exc:
                    duration = time.time() - t0
                    failed_count += 1
                    error_rows.append({'time': stamp(), 'model': model_name, 'method': method,
                                       'seed': seed, 'error': repr(exc)})
                    status_rows.append({'time': stamp(), 'model': model_name, 'method': method,
                                        'seed': seed, 'status': 'FAILED', 'seconds': duration})
                    save_json(error_path(model_name, method, seed), {
                        'status': 'FAILED', 'model': model_name, 'method': method,
                        'seed': seed, 'error': repr(exc), 'traceback': traceback.format_exc()
                    })
                    save_rows(status_rows, STATUS_FILE)
                    save_rows(error_rows, ERROR_FILE)
                    print(f'[FAILED] {model_name} | {method} | seed_{seed}: {exc}')

    completed_files = sum(completed_path(m, method, seed).exists()
                          for method in METHODS for seed in SEEDS for m in MODELS)
    failed_files = sum(error_path(m, method, seed).exists() and
                       not completed_path(m, method, seed).exists()
                       for method in METHODS for seed in SEEDS for m in MODELS)
    incomplete = TOTAL_EXPERIMENTS - completed_files - failed_files
    final = {
        'time': stamp(), 'expected_experiments': TOTAL_EXPERIMENTS,
        'completed': completed_files, 'failed': failed_files, 'incomplete': incomplete,
        'status': 'COMPLETE' if completed_files == TOTAL_EXPERIMENTS else 'INCOMPLETE',
        'test_set_used': False, 'cross_validation_used': False,
        'methods': METHODS, 'seeds': SEEDS, 'models': MODELS
    }
    save_rows(status_rows, STATUS_FILE)
    save_rows(summary_rows, SUMMARY_FILE)
    write_hdim_summary()
    save_rows(error_rows, ERROR_FILE)
    save_json(FINAL_STATUS_FILE, final)
    print('=' * 100)
    print('[FINAL STATUS]')
    print(json.dumps(final, indent=2, ensure_ascii=False))
    print('=' * 100)


if __name__ == '__main__':
    main()
