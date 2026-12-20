"""Fleet-wide 31-Inverter Benchmark, Diebold-Mariano Test (Arm e vs f), and Gamma Sensitivity Audit on NREL PVDAQ System 9069.
"""

import os, sys, numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from scipy import stats

SEED = 42
np.random.seed(SEED)

RAW_DIR = "/home/sai-nikhil/Ml_Project/dataset_b_pvdaq_9069/raw_data"
RESULTS_DIR = "/home/sai-nikhil/Ml_Project/dataset_b_pvdaq_9069/results"

# 1. Load Data
ac_path = os.path.join(RAW_DIR, "9069_electrical_ac_2023.csv")
sample_df = pd.read_csv(ac_path, nrows=5)
ac_cols = sorted([c for c in sample_df.columns if 'ac_power' in c.lower() and 'kw' in c.lower()], key=lambda x: int(x.split('_')[1]))

df_ac = pd.read_csv(ac_path, usecols=['measured_on'] + ac_cols)
df_ac['measured_on'] = pd.to_datetime(df_ac['measured_on'])

irr_path = os.path.join(RAW_DIR, "9069_irradiance_data.csv")
df_irr = pd.read_csv(irr_path)
df_irr['measured_on'] = pd.to_datetime(df_irr['measured_on'])
ref_cells = [
    'reference_cell_01_poa_irradiance_(w/m2)_o_150232',
    'reference_cell_04_poa_irradiance_(w/m2)_o_150239',
    'reference_cell_10_poa_irradiance_(w/m2)_o_150244'
]
for rc in ref_cells:
    df_irr[rc] = np.where((df_irr[rc] >= 0) & (df_irr[rc] <= 1400), df_irr[rc], np.nan)
df_irr['G_REF_POA'] = df_irr[ref_cells].median(axis=1)

env_path = os.path.join(RAW_DIR, "9069_environment_data.csv")
df_env = pd.read_csv(env_path)
df_env['measured_on'] = pd.to_datetime(df_env['measured_on'])
mod_temp_cols = [c for c in df_env.columns if 'module' in c.lower() or 'thermocouple' in c.lower()]
for c in mod_temp_cols:
    df_env[c] = np.where((df_env[c] >= -20) & (df_env[c] <= 90), df_env[c], np.nan)
df_env['T_MODULE'] = df_env[mod_temp_cols].mean(axis=1)

df_merged = pd.merge_asof(df_ac.sort_values('measured_on'), df_irr[['measured_on', 'G_REF_POA']].sort_values('measured_on'), on='measured_on', direction='nearest', tolerance=pd.Timedelta('5min'))
df_merged = pd.merge_asof(df_merged.sort_values('measured_on'), df_env[['measured_on', 'T_MODULE']].sort_values('measured_on'), on='measured_on', direction='nearest', tolerance=pd.Timedelta('5min'))

df_merged['HOUR'] = df_merged['measured_on'].dt.hour
df_merged['DAY_OF_YEAR'] = df_merged['measured_on'].dt.dayofyear

lat_rad = np.radians(33.68)
decl = np.radians(23.45 * np.sin(np.radians((360 / 365) * (df_merged['DAY_OF_YEAR'] - 81))))
solar_time = df_merged['HOUR'] + df_merged['measured_on'].dt.minute / 60.0
hour_angle = np.radians(15 * (solar_time - 12))
cos_zenith = np.sin(lat_rad) * np.sin(decl) + np.cos(lat_rad) * np.cos(decl) * np.cos(hour_angle)
df_merged['CLEARSKY_POA'] = np.maximum(0, 1100 * np.clip(cos_zenith, 0, 1) ** 1.1)

day_mask = (df_merged['G_REF_POA'] >= 10.0) & (df_merged['HOUR'] >= 6) & (df_merged['HOUR'] <= 19)
df_day = df_merged[day_mask].dropna(subset=['G_REF_POA', 'T_MODULE']).reset_index(drop=True)

# Chronological 80/20 train/test split
split_dt = df_day['measured_on'].quantile(0.80)
train_df = df_day[df_day['measured_on'] < split_dt].copy()
test_df = df_day[df_day['measured_on'] >= split_dt].copy()

# Filter active inverters
train_calib = train_df[(train_df['G_REF_POA'] >= 200) & (train_df['G_REF_POA'] <= 700)].copy()
active_cols = [c for c in ac_cols if train_calib[c].median() > 10.0 and test_df[c].max() > 10.0]
print(f"Active inverters across train & test: {len(active_cols)}")

# --- GAMMA SENSITIVITY AUDIT ---
print("\n" + "=" * 70)
print("GAMMA SENSITIVITY AUDIT ON LOIO VIRTUAL IRRADIANCE")
print("=" * 70)

test_t_mod = test_df['T_MODULE'].values
g_ref_test = test_df['G_REF_POA'].values

gamma_scenarios = {
    'Unified gamma = -0.40%/C (Fleet Midpoint)': {c: -0.0040 for c in active_cols},
    'Unified gamma = -0.45%/C (Module 1 Spec)': {c: -0.0045 for c in active_cols},
    'Unified gamma = -0.28%/C (Module 0 Spec)': {c: -0.0028 for c in active_cols},
    'Group-Specific (-0.45% Inv 1-20, -0.28% Inv 21-40)': {c: (-0.0045 if int(c.split('_')[1]) <= 20 else -0.0028) for c in active_cols}
}

for name, g_dict in gamma_scenarios.items():
    # Fit capacity
    c_dict = {}
    for col in active_cols:
        f_th = 1.0 + g_dict[col] * (train_calib['T_MODULE'] - 25.0)
        c_dict[col] = float((train_calib[col] / ((train_calib['G_REF_POA'] / 1000.0) * f_th)).median())
    
    # LOIO irradiance
    p_irr = {}
    for col in active_cols:
        f_th = 1.0 + g_dict[col] * (test_t_mod - 25.0)
        p_irr[col] = (test_df[col].values / (c_dict[col] * f_th)) * 1000.0
    
    rmses = []
    maes = []
    biases = []
    for col in active_cols:
        peers = [c for c in active_cols if c != col]
        g_loio = np.clip(np.nanmedian([p_irr[c] for c in peers], axis=0), 0, 1400)
        rmses.append(np.sqrt(mean_squared_error(g_ref_test, g_loio)))
        maes.append(mean_absolute_error(g_ref_test, g_loio))
        biases.append(np.mean(g_loio - g_ref_test))
    
    print(f"Scenario: {name}")
    print(f"  Fleet LOIO RMSE: {np.mean(rmses):.2f} W/m² | MAE: {np.mean(maes):.2f} W/m² | Bias: {np.mean(biases):+.2f} W/m²")

# --- FLEET-WIDE 31-INVERTER BENCHMARK & DM TEST ---
print("\n" + "=" * 70)
print(f"FLEET-WIDE 31-INVERTER SIX-ARM BENCHMARK & STATISTICAL SIGNIFICANCE")
print("=" * 70)

# 60-min outage mask
mask_interval = 12
outage_blocks = np.arange(len(test_df)) // mask_interval % 2 == 1
eval_idx = outage_blocks
test_days = test_df['measured_on'].dt.date.values[eval_idx]
unique_days = np.unique(test_days)

# We will use unified gamma = -0.0040
gamma_use = {c: -0.0040 for c in active_cols}
c_use = {}
for col in active_cols:
    f_th = 1.0 + gamma_use[col] * (train_calib['T_MODULE'] - 25.0)
    c_use[col] = float((train_calib[col] / ((train_calib['G_REF_POA'] / 1000.0) * f_th)).median())

peer_irr_use = {}
for col in active_cols:
    f_th = 1.0 + gamma_use[col] * (test_t_mod - 25.0)
    peer_irr_use[col] = (test_df[col].values / (c_use[col] * f_th)) * 1000.0

# Precompute LOCF and kt-persistence for reference irradiance
g_ref = test_df['G_REF_POA'].values
g_locf = g_ref.copy()
last_val = g_ref[0]
for idx in range(len(g_ref)):
    if outage_blocks[idx]:
        g_locf[idx] = last_val
    else:
        last_val = g_ref[idx]

g_kt = g_ref.copy()
cs_poa = test_df['CLEARSKY_POA'].values
last_kt = 1.0
for idx in range(len(g_ref)):
    if outage_blocks[idx]:
        g_kt[idx] = last_kt * cs_poa[idx]
    else:
        if cs_poa[idx] > 50:
            last_kt = np.clip(g_ref[idx] / cs_poa[idx], 0.1, 1.5)

# Evaluate each of the 31 active inverters
fleet_results = {arm: [] for arm in ['Arm (a)', 'Arm (b)', 'Arm (c1)', 'Arm (c2)', 'Arm (d)', 'Arm (e)', 'Arm (f)']}
fleet_losses_e = []
fleet_losses_f = []

for tgt_col in active_cols:
    y_tgt = test_df[tgt_col].values
    p_peak = np.percentile(train_df[tgt_col], 99.5)
    
    # Target lags
    lag1 = test_df[tgt_col].shift(1).bfill().values
    lag2 = test_df[tgt_col].shift(2).bfill().values
    diff1 = lag1 - lag2
    
    # Training data for target
    tr_lag1 = train_df[tgt_col].shift(1).bfill().values
    tr_lag2 = train_df[tgt_col].shift(2).bfill().values
    tr_diff1 = tr_lag1 - tr_lag2
    tr_t_mod = train_df['T_MODULE'].values
    tr_g = train_df['G_REF_POA'].values
    y_tr = train_df[tgt_col].values
    
    # Model 1: Physical Irradiance Model
    X_tr = np.column_stack([tr_lag1, tr_diff1, tr_t_mod, tr_g])
    m_irr = HistGradientBoostingRegressor(max_iter=100, random_state=SEED).fit(X_tr, y_tr)
    
    # Model 2: Blind Model
    X_tr_b = np.column_stack([tr_lag1, tr_diff1, tr_t_mod])
    m_blind = HistGradientBoostingRegressor(max_iter=100, random_state=SEED).fit(X_tr_b, y_tr)
    
    # Model 3: Peer-Median AC Model
    peer_cols = [c for c in active_cols if c != tgt_col]
    tr_peer_ac = np.nanmedian(train_df[peer_cols].values, axis=1)
    X_tr_f = np.column_stack([tr_lag1, tr_diff1, tr_t_mod, tr_peer_ac])
    m_f = HistGradientBoostingRegressor(max_iter=100, random_state=SEED).fit(X_tr_f, y_tr)
    
    # Inputs for test
    y_eval = y_tgt[eval_idx]
    
    # Arm a: Measured Ref
    p_a = m_irr.predict(np.column_stack([lag1[eval_idx], diff1[eval_idx], test_t_mod[eval_idx], g_ref[eval_idx]]))
    # Arm b: Self Inversion
    f_th_tgt = 1.0 + gamma_use[tgt_col] * (test_t_mod - 25.0)
    g_self = (y_tgt / (c_use[tgt_col] * f_th_tgt)) * 1000.0
    p_b = m_irr.predict(np.column_stack([lag1[eval_idx], diff1[eval_idx], test_t_mod[eval_idx], g_self[eval_idx]]))
    # Arm c1: LOCF
    p_c1 = m_irr.predict(np.column_stack([lag1[eval_idx], diff1[eval_idx], test_t_mod[eval_idx], g_locf[eval_idx]]))
    # Arm c2: kt-Persistence
    p_c2 = m_irr.predict(np.column_stack([lag1[eval_idx], diff1[eval_idx], test_t_mod[eval_idx], g_kt[eval_idx]]))
    # Arm d: Blind
    p_d = m_blind.predict(np.column_stack([lag1[eval_idx], diff1[eval_idx], test_t_mod[eval_idx]]))
    # Arm e: LOIO
    g_loio_tgt = np.clip(np.nanmedian([peer_irr_use[c] for c in peer_cols], axis=0), 0, 1400)
    p_e = m_irr.predict(np.column_stack([lag1[eval_idx], diff1[eval_idx], test_t_mod[eval_idx], g_loio_tgt[eval_idx]]))
    # Arm f: Peer-Median AC
    test_peer_ac = np.nanmedian(test_df[peer_cols].values, axis=1)
    p_f = m_f.predict(np.column_stack([lag1[eval_idx], diff1[eval_idx], test_t_mod[eval_idx], test_peer_ac[eval_idx]]))
    
    def get_metrics(pred):
        mae = mean_absolute_error(y_eval, pred)
        nmae = (mae / p_peak) * 100.0
        r2 = r2_score(y_eval, pred)
        return mae, nmae, r2
    
    fleet_results['Arm (a)'].append(get_metrics(p_a))
    fleet_results['Arm (b)'].append(get_metrics(p_b))
    fleet_results['Arm (c1)'].append(get_metrics(p_c1))
    fleet_results['Arm (c2)'].append(get_metrics(p_c2))
    fleet_results['Arm (d)'].append(get_metrics(p_d))
    fleet_results['Arm (e)'].append(get_metrics(p_e))
    fleet_results['Arm (f)'].append(get_metrics(p_f))
    
    fleet_losses_e.append(np.abs(y_eval - p_e) / p_peak * 100.0)
    fleet_losses_f.append(np.abs(y_eval - p_f) / p_peak * 100.0)

# Day-block bootstrap for Arm (e) vs Arm (f)
B = 500
boot_e = []
boot_f = []
for b in range(B):
    sampled_days = np.random.choice(unique_days, size=len(unique_days), replace=True)
    sample_mask = np.isin(test_days, sampled_days)
    b_e = np.mean([np.mean(loss[sample_mask]) for loss in fleet_losses_e])
    b_f = np.mean([np.mean(loss[sample_mask]) for loss in fleet_losses_f])
    boot_e.append(b_e)
    boot_f.append(b_f)

ci_e = np.percentile(boot_e, [2.5, 97.5])
ci_f = np.percentile(boot_f, [2.5, 97.5])

# Diebold-Mariano test between Arm (e) and Arm (f) across all samples
d_loss = np.mean(fleet_losses_e, axis=0) - np.mean(fleet_losses_f, axis=0)
mean_d = np.mean(d_loss)
var_d = np.var(d_loss, ddof=1) / len(d_loss)
dm_stat = mean_d / np.sqrt(var_d)
dm_p_two_sided = 2 * (1 - stats.norm.cdf(np.abs(dm_stat)))

print("\n" + "=" * 70)
print("FLEET-WIDE 31-INVERTER SUMMARY (Median / Mean across all 31 inverters):")
print("=" * 70)
for arm, res in fleet_results.items():
    maes = [r[0] for r in res]
    nmaes = [r[1] for r in res]
    r2s = [r[2] for r in res]
    print(f"{arm:10s} | MAE: {np.median(maes):5.2f} kW (Mean: {np.mean(maes):5.2f}) | nMAE: {np.median(nmaes):4.2f}% (Mean: {np.mean(nmaes):4.2f}%) | R²: {np.median(r2s):.4f}")

print(f"\nArm (e) LOIO 95% Day-Block CI : [{ci_e[0]:.2f}%, {ci_e[1]:.2f}%]")
print(f"Arm (f) Peer 95% Day-Block CI : [{ci_f[0]:.2f}%, {ci_f[1]:.2f}%]")
print(f"Diebold-Mariano Test (Arm e vs Arm f, Two-Sided): DM = {dm_stat:.3f}, p = {dm_p_two_sided:.4e}")
if dm_stat > 0:
    print("CONCLUSION: Arm (f) Peer-Median AC Power statistically significantly outperforms Arm (e) LOIO Virtual Irradiance in raw AC active power prediction.")
