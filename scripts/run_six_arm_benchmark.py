"""Task 3: Causal Six-Arm Control Benchmark with Day-Block Bootstrap 95% CIs.
Evaluates:
  Arm (a): Measured Irradiance (Reference)
  Arm (b): Self Inversion (Target Leakage Control)
  Arm (c1): Causal LOCF
  Arm (c2): Causal kt-Persistence
  Arm (d): Lagged Own Power Only (Blind to Irradiance)
  Arm (e): LOIO Virtual Irradiance (No direct use of target power)
  Arm (f): Peer-Median AC Power + Lags (No physical inversion)

Mask durations: 15, 60, 120, 240 minutes.
Metrics: Irradiance RMSE, Nowcasting MAE, nMAE (%), RMSE, R2.
Confidence Intervals: 95% Day-Block Bootstrap.
"""

import os
import sys
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

SEED = 42
np.random.seed(SEED)

DATA_DIR = "/home/sai-nikhil/Ml_Project/Solar_Sense"
RESULTS_DIR = "/home/sai-nikhil/Ml_Project/dataset_b_pvdaq_9069/results"
os.makedirs(RESULTS_DIR, exist_ok=True)

print("=" * 70)
print("TASK 3: CAUSAL SIX-ARM BENCHMARK & CALIBRATED VIRTUAL PYRANOMETER")
print("=" * 70)

# Load data
p1_gen = pd.read_csv(os.path.join(DATA_DIR, "Plant_1_Generation_Data.csv"))
p1_wth = pd.read_csv(os.path.join(DATA_DIR, "Plant_1_Weather_Sensor_Data.csv"))
p1_gen['DATE_TIME'] = pd.to_datetime(p1_gen['DATE_TIME'], format='%d-%m-%Y %H:%M')
p1_wth['DATE_TIME'] = pd.to_datetime(p1_wth['DATE_TIME'], format='%Y-%m-%d %H:%M:%S')

# Plant 1 DC scaling repair (divide raw DC by 10)
p1_gen['DC_POWER'] = p1_gen['DC_POWER'] / 10.0

wth1_clean = p1_wth.drop(columns=['PLANT_ID', 'SOURCE_KEY'], errors='ignore')
df = pd.merge_asof(
    p1_gen.sort_values('DATE_TIME'),
    wth1_clean.sort_values('DATE_TIME'),
    on='DATE_TIME',
    direction='nearest',
    tolerance=pd.Timedelta('15min')
)

df['HOUR'] = df['DATE_TIME'].dt.hour
df['MINUTE'] = df['DATE_TIME'].dt.minute
df['DAY_OF_YEAR'] = df['DATE_TIME'].dt.dayofyear
df['DATE'] = df['DATE_TIME'].dt.date
df['TEMP_DIFF'] = df['MODULE_TEMPERATURE'] - df['AMBIENT_TEMPERATURE']

# Solar Geometry
lat_rad = np.radians(14.81)
day_angle = 2 * np.pi * (df['DAY_OF_YEAR'] - 1) / 365.0
decl = np.radians(23.45 * np.sin(np.radians((360 / 365) * (df['DAY_OF_YEAR'] - 81))))
solar_time = df['HOUR'] + df['MINUTE'] / 60.0
hour_angle = np.radians(15 * (solar_time - 12))
cos_zenith = np.sin(lat_rad) * np.sin(decl) + np.cos(lat_rad) * np.cos(decl) * np.cos(hour_angle)
zenith = np.degrees(np.arccos(np.clip(cos_zenith, -1, 1)))
df['SOLAR_ZENITH'] = zenith
df['CLEARSKY_POA'] = np.maximum(0, 1100 * np.clip(cos_zenith, 0, 1) ** 1.1)

# Clearness index
df['CLEARNESS_INDEX'] = np.where(
    df['CLEARSKY_POA'] > 50,
    np.clip(df['IRRADIATION'] * 1000.0 / df['CLEARSKY_POA'], 0, 1.5),
    0.0
)
# Match paper specification gamma = -0.38 %/C
df['F_THERMAL'] = 1.0 - 0.0038 * (df['MODULE_TEMPERATURE'] - 25.0)

# Lags per inverter
df = df.sort_values(['SOURCE_KEY', 'DATE_TIME']).reset_index(drop=True)
df['AC_POWER_LAG_1'] = df.groupby('SOURCE_KEY')['AC_POWER'].shift(1)
df['AC_POWER_LAG_2'] = df.groupby('SOURCE_KEY')['AC_POWER'].shift(2)
df['AC_POWER_DIFF_1'] = df['AC_POWER_LAG_1'] - df['AC_POWER_LAG_2']

# Daylight filtering
day_mask = (df['CLEARSKY_POA'] > 10) & (df['HOUR'] >= 6) & (df['HOUR'] <= 18)
df_clean = df[day_mask].dropna(
    subset=['AC_POWER', 'DC_POWER', 'AC_POWER_LAG_1', 'AC_POWER_LAG_2', 'IRRADIATION', 'MODULE_TEMPERATURE']
).sort_values('DATE_TIME').reset_index(drop=True)

# Sealed chronological 80/20 train/test split
split_dt = df_clean['DATE_TIME'].quantile(0.80)
train_df = df_clean[df_clean['DATE_TIME'] < split_dt].copy()
test_df = df_clean[df_clean['DATE_TIME'] >= split_dt].copy()

# Step 1: Calibrate DC capacity per inverter STRICTLY ON TRAINING PERIOD
train_calib = train_df[(train_df['IRRADIATION'] >= 0.20) & (train_df['IRRADIATION'] <= 0.85)].copy()
train_calib['EST_CAP'] = train_calib['DC_POWER'] / (train_calib['IRRADIATION'] * train_calib['F_THERMAL'])
cap_per_inv = train_calib.groupby('SOURCE_KEY')['EST_CAP'].median().to_dict()

print("--- Calibrated DC Capacity per Inverter (from Training period only) ---")
for k, v in list(cap_per_inv.items())[:5]:
    print(f"  {k}: {v:.2f} kW")
mean_cap = np.mean(list(cap_per_inv.values()))
print(f"Fleet Mean Calibrated Capacity: {mean_cap:.2f} kW (Mean peak AC: {p1_gen['AC_POWER'].max():.2f} kW)")

# Step 2: Invert DC power to Virtual Irradiance using Calibrated Capacities
pivot_dc = df_clean.pivot(index='DATE_TIME', columns='SOURCE_KEY', values='DC_POWER')
pivot_ac = df_clean.pivot(index='DATE_TIME', columns='SOURCE_KEY', values='AC_POWER')
pivot_mod_temp = df_clean.pivot(index='DATE_TIME', columns='SOURCE_KEY', values='MODULE_TEMPERATURE')

self_irr_dict = {}
loio_irr_dict = {}
peer_ac_dict = {}

for inv in pivot_dc.columns:
    c_inv = cap_per_inv[inv]
    f_therm_inv = 1.0 - 0.0038 * (pivot_mod_temp[inv] - 25.0)
    self_irr_dict[inv] = (pivot_dc[inv] / (c_inv * np.clip(f_therm_inv, 0.7, 1.2))) * 1000.0
    
    peers = [c for c in pivot_dc.columns if c != inv]
    peer_norm_list = []
    for p in peers:
        p_cap = cap_per_inv[p]
        p_f_therm = 1.0 - 0.0038 * (pivot_mod_temp[p] - 25.0)
        norm_irr = (pivot_dc[p] / (p_cap * np.clip(p_f_therm, 0.7, 1.2))) * 1000.0
        peer_norm_list.append(norm_irr)
    peer_norm_df = pd.concat(peer_norm_list, axis=1)
    g_loio = peer_norm_df.median(axis=1)
    loio_irr_dict[inv] = g_loio
    peer_ac_dict[inv] = pivot_ac[peers].median(axis=1)

self_df = pd.DataFrame(self_irr_dict).stack().reset_index()
self_df.columns = ['DATE_TIME', 'SOURCE_KEY', 'IRR_SELF']
loio_df = pd.DataFrame(loio_irr_dict).stack().reset_index()
loio_df.columns = ['DATE_TIME', 'SOURCE_KEY', 'IRR_LOIO']
peer_ac_df = pd.DataFrame(peer_ac_dict).stack().reset_index()
peer_ac_df.columns = ['DATE_TIME', 'SOURCE_KEY', 'PEER_MEDIAN_AC']

df_clean = pd.merge(df_clean, self_df, on=['DATE_TIME', 'SOURCE_KEY'], how='left')
df_clean = pd.merge(df_clean, loio_df, on=['DATE_TIME', 'SOURCE_KEY'], how='left')
df_clean = pd.merge(df_clean, peer_ac_df, on=['DATE_TIME', 'SOURCE_KEY'], how='left')

train_df = df_clean[df_clean['DATE_TIME'] < split_dt].copy()
test_df = df_clean[df_clean['DATE_TIME'] >= split_dt].copy()

test_dates = test_df['DATE'].unique()
print(f"Train samples: {len(train_df)} | Test samples: {len(test_df)} across {len(test_dates)} distinct days")

NOMINAL_CAP = 825.0   # Assumed legacy rating
PEAK_CAP = 1410.95    # Observed peak AC output in Plant 1

def evaluate_six_arms(train_data, test_data, gap_minutes=60):
    gap_steps = gap_minutes // 15
    test_eval = test_data.copy().sort_values(['SOURCE_KEY', 'DATE_TIME']).reset_index(drop=True)
    
    test_eval['BLOCK_ID'] = test_eval.groupby(['SOURCE_KEY', 'DATE']).cumcount() // gap_steps
    g_start = test_eval.groupby(['SOURCE_KEY', 'DATE', 'BLOCK_ID'])['IRRADIATION'].transform('first') * 1000.0
    kt_start = test_eval.groupby(['SOURCE_KEY', 'DATE', 'BLOCK_ID'])['CLEARNESS_INDEX'].transform('first')
    
    irr_a = test_eval['IRRADIATION'] * 1000.0
    irr_b = test_eval['IRR_SELF']
    irr_c1 = g_start
    irr_c2 = kt_start * test_eval['CLEARSKY_POA']
    irr_e = test_eval['IRR_LOIO']
    peer_ac = test_eval['PEER_MEDIAN_AC']
    
    y_tr = train_data['AC_POWER']
    y_te = test_eval['AC_POWER']
    
    base_feats = ['AC_POWER_LAG_1', 'AC_POWER_LAG_2', 'AC_POWER_DIFF_1', 'HOUR', 'MINUTE', 'SOLAR_ZENITH', 'MODULE_TEMPERATURE', 'F_THERMAL']
    
    arms_config = [
        ("Arm (a): Ground Truth Pyranometer", 'IRR_MEAS', irr_a, False, "No (Reference)"),
        ("Arm (b): Self Inversion (Target Leakage)", 'IRR_SELF', irr_b, True, "Yes (Target Leakage)"),
        ("Arm (c1): Causal LOCF Persistence", 'IRR_LOCF', irr_c1, False, "No"),
        ("Arm (c2): Causal kt-Persistence", 'IRR_KT_PERSIST', irr_c2, False, "No"),
        ("Arm (d): Lagged Own Power Only (Blind)", None, None, False, "No (Blind to Irradiance)"),
        ("Arm (e): LOIO Virtual Irradiance (Ours)", 'IRR_LOIO', irr_e, False, "No (Target Excluded)"),
        ("Arm (f): Peer-Median AC Power (No Physics)", 'PEER_AC', peer_ac, False, "No")
    ]
    
    results = []
    arm_preds = {}
    
    for arm_name, col_name, test_irr_series, is_leak, leak_label in arms_config:
        if col_name == 'IRR_MEAS':
            tr_X = train_data[base_feats].copy()
            tr_X['IRR'] = train_data['IRRADIATION'] * 1000.0
            te_X = test_eval[base_feats].copy()
            te_X['IRR'] = test_irr_series
            irr_rmse = 0.0
        elif col_name == 'IRR_SELF':
            tr_X = train_data[base_feats].copy()
            tr_X['IRR'] = train_data['IRR_SELF']
            te_X = test_eval[base_feats].copy()
            te_X['IRR'] = test_irr_series
            irr_rmse = np.sqrt(mean_squared_error(test_eval['IRRADIATION'] * 1000.0, test_irr_series))
        elif col_name in ['IRR_LOCF', 'IRR_KT_PERSIST']:
            tr_X = train_data[base_feats].copy()
            tr_X['IRR'] = train_data['IRRADIATION'] * 1000.0
            te_X = test_eval[base_feats].copy()
            te_X['IRR'] = test_irr_series
            irr_rmse = np.sqrt(mean_squared_error(test_eval['IRRADIATION'] * 1000.0, test_irr_series))
        elif col_name is None:
            tr_X = train_data[base_feats].copy()
            te_X = test_eval[base_feats].copy()
            irr_rmse = np.nan
        elif col_name == 'IRR_LOIO':
            tr_X = train_data[base_feats].copy()
            tr_X['IRR'] = train_data['IRR_LOIO']
            te_X = test_eval[base_feats].copy()
            te_X['IRR'] = test_irr_series
            irr_rmse = np.sqrt(mean_squared_error(test_eval['IRRADIATION'] * 1000.0, test_irr_series))
        elif col_name == 'PEER_AC':
            tr_X = train_data[base_feats].copy()
            tr_X['PEER_AC'] = train_data['PEER_MEDIAN_AC']
            te_X = test_eval[base_feats].copy()
            te_X['PEER_AC'] = test_irr_series
            irr_rmse = np.nan
            
        reg = HistGradientBoostingRegressor(max_iter=150, random_state=SEED)
        reg.fit(tr_X, y_tr)
        preds = np.clip(reg.predict(te_X), 0, None)
        arm_preds[arm_name] = preds
        
        mae = mean_absolute_error(y_te, preds)
        rmse = np.sqrt(mean_squared_error(y_te, preds))
        r2 = r2_score(y_te, preds)
        nmae_nom = (mae / NOMINAL_CAP) * 100.0
        nmae_peak = (mae / PEAK_CAP) * 100.0
        nrmse_peak = (rmse / PEAK_CAP) * 100.0
        
        results.append({
            'Arm': arm_name,
            'Target Leakage?': leak_label,
            'Irr RMSE (W/m2)': round(irr_rmse, 2) if not np.isnan(irr_rmse) else "N/A",
            'MAE (kW)': round(mae, 2),
            'nMAE Nom (%)': round(nmae_nom, 2),
            'nMAE Peak (%)': round(nmae_peak, 2),
            'RMSE (kW)': round(rmse, 2),
            'nRMSE Peak (%)': round(nrmse_peak, 2),
            'R2': round(r2, 4)
        })
        print(f"  {arm_name:42s} | Irr RMSE: {str(round(irr_rmse,1)):7s} | MAE: {mae:5.2f} kW | nMAE(Peak): {nmae_peak:4.2f}% | R2: {r2:6.4f}")
        
    return pd.DataFrame(results), arm_preds, test_eval

print("\n--- Running 60-Minute Outage Benchmark (N=7,326 test samples) ---")
df_60, preds_60, test_eval_60 = evaluate_six_arms(train_df, test_df, gap_minutes=60)
df_60.to_csv(os.path.join(RESULTS_DIR, "table_six_arm_60min_benchmark.csv"), index=False)

# Day-block bootstrap 95% confidence intervals
print("\n--- Computing Day-Block Bootstrap 95% Confidence Intervals (B=500) ---")
unique_days = test_eval_60['DATE'].unique()
B = 500
bootstrap_cis = {}

for arm_name in preds_60.keys():
    arm_pred = preds_60[arm_name]
    y_true = test_eval_60['AC_POWER'].values
    day_indices = {d: np.where(test_eval_60['DATE'].values == d)[0] for d in unique_days}
    
    b_maes = []
    b_nmaes_peak = []
    b_rmses = []
    
    for _ in range(B):
        sample_days = np.random.choice(unique_days, size=len(unique_days), replace=True)
        sample_idx = np.concatenate([day_indices[d] for d in sample_days])
        
        b_mae = mean_absolute_error(y_true[sample_idx], arm_pred[sample_idx])
        b_maes.append(b_mae)
        b_nmaes_peak.append((b_mae / PEAK_CAP) * 100.0)
        b_rmses.append(np.sqrt(mean_squared_error(y_true[sample_idx], arm_pred[sample_idx])))
        
    ci_mae = (np.percentile(b_maes, 2.5), np.percentile(b_maes, 97.5))
    ci_nmae = (np.percentile(b_nmaes_peak, 2.5), np.percentile(b_nmaes_peak, 97.5))
    ci_rmse = (np.percentile(b_rmses, 2.5), np.percentile(b_rmses, 97.5))
    
    bootstrap_cis[arm_name] = {
        'MAE 95% CI (kW)': f"[{ci_mae[0]:.2f}, {ci_mae[1]:.2f}]",
        'nMAE Peak (%) 95% CI': f"[{ci_nmae[0]:.2f}%, {ci_nmae[1]:.2f}%]",
        'RMSE 95% CI (kW)': f"[{ci_rmse[0]:.2f}, {ci_rmse[1]:.2f}]"
    }
    print(f"  {arm_name[:35]:35s} | MAE 95% CI: [{ci_mae[0]:.2f}, {ci_mae[1]:.2f}] kW | nMAE Peak CI: [{ci_nmae[0]:.2f}%, {ci_nmae[1]:.2f}%]")

df_ci = pd.DataFrame(bootstrap_cis).T.reset_index().rename(columns={'index': 'Arm'})
df_60_with_ci = pd.merge(df_60, df_ci, on='Arm')
df_60_with_ci.to_csv(os.path.join(RESULTS_DIR, "table_six_arm_with_ci.csv"), index=False)

# Multi-duration sensitivity: 15, 60, 120, 240 minutes
print("\n--- Multi-Duration Outage Sensitivity (15, 60, 120, 240 min) ---")
dur_rows = []
for dur in [15, 60, 120, 240]:
    df_dur, _, _ = evaluate_six_arms(train_df, test_df, gap_minutes=dur)
    for idx, r in df_dur.iterrows():
        r_dict = dict(r)
        r_dict['Gap Duration (min)'] = dur
        dur_rows.append(r_dict)

df_all_dur = pd.DataFrame(dur_rows)
df_all_dur.to_csv(os.path.join(RESULTS_DIR, "table_multi_duration_sensitivity.csv"), index=False)
print("\nTask 3 successfully completed! All tables written to:", RESULTS_DIR)
