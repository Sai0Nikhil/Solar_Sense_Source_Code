"""Script to evaluate physics ablations, thermal fallbacks, and error breakdown by condition
as requested by Claude garu for SolarSense.
"""
import os
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, mean_absolute_error

DATA_DIR = "/home/sai-nikhil/Ml_Project/Solar_Sense"
RESULTS_DIR = "/home/sai-nikhil/Ml_Project/dataset_b_pvdaq_9069/results"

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

# Ground truth irradiance in W/m2
df['G_TRUE'] = df['IRRADIATION'] * 1000.0

# Daylight filtering
day_mask = (df['CLEARSKY_POA'] > 10) & (df['HOUR'] >= 6) & (df['HOUR'] <= 18)
df_clean = df[day_mask].dropna(
    subset=['AC_POWER', 'DC_POWER', 'IRRADIATION', 'MODULE_TEMPERATURE']
).sort_values('DATE_TIME').reset_index(drop=True)

# 80/20 Chronological train/test split
split_dt = df_clean['DATE_TIME'].quantile(0.80)
train_df = df_clean[df_clean['DATE_TIME'] < split_dt].copy()
test_df = df_clean[df_clean['DATE_TIME'] >= split_dt].copy()

# Fit effective DC capacity strictly on train (gamma = -0.0038)
train_f_therm = 1.0 - 0.0038 * (train_df['MODULE_TEMPERATURE'] - 25.0)
train_calib = train_df[(train_df['IRRADIATION'] >= 0.20) & (train_df['IRRADIATION'] <= 0.85)].copy()
train_calib['EST_CAP'] = train_calib['DC_POWER'] / (train_calib['IRRADIATION'] * train_f_therm)
cap_per_inv = train_calib.groupby('SOURCE_KEY')['EST_CAP'].median().to_dict()

# Pivots for test data
pivot_dc = test_df.pivot(index='DATE_TIME', columns='SOURCE_KEY', values='DC_POWER')
test_wth = test_df.drop_duplicates('DATE_TIME').set_index('DATE_TIME').reindex(pivot_dc.index)
g_true = test_wth['G_TRUE'].values

# Thermal factors under various scenarios:
# 1. Measured module temp:
t_mod = test_wth['MODULE_TEMPERATURE'].values
t_amb = test_wth['AMBIENT_TEMPERATURE'].values
cs_poa = test_wth['CLEARSKY_POA'].values

f_therm_measured = 1.0 - 0.0038 * (t_mod - 25.0)

# 2. Ambient temp fallback (King/NOCT approximation using clearsky POA):
# T_mod_est = T_amb + (G_cs / 1000) * delta_T_NOCT, delta_T_NOCT ~ 28 C for ground mount
t_mod_amb_fallback = t_amb + (cs_poa / 1000.0) * 28.0
f_therm_amb_fallback = 1.0 - 0.0038 * (t_mod_amb_fallback - 25.0)

# 3. Complete station loss (fixed STC 25 C, i.e. no thermal correction):
f_therm_no_temp = np.ones_like(t_mod)

def compute_virtual_irradiance(pivot, cap_dict, f_therm_series, leave_one_out=True):
    inv_list = pivot.columns
    estimates_per_inv = []
    for inv in inv_list:
        if leave_one_out:
            peers = [c for c in inv_list if c != inv]
        else:
            peers = list(inv_list)
        
        # Invert peer DC power
        peer_irr_list = []
        for p in peers:
            p_cap = cap_dict[p]
            p_dc = pivot[p].values
            p_irr = (p_dc / (p_cap * f_therm_series)) * 1000.0
            peer_irr_list.append(p_irr)
        
        peer_matrix = np.array(peer_irr_list) # shape (N_peers, T)
        g_est = np.nanmedian(peer_matrix, axis=0)
        estimates_per_inv.append(g_est)
    
    # Return overall array flattened across inverters or test samples
    return np.array(estimates_per_inv)

print("=" * 70)
print("EXPERIMENT 1: PHYSICS ABLATION & THERMAL SENSOR FALLBACKS")
print("=" * 70)

# Run reconstructions
# A: Baseline LOIO with measured module temperature
loio_measured = compute_virtual_irradiance(pivot_dc, cap_per_inv, f_therm_measured, leave_one_out=True)
# B: All-Fleet Median (no leave-one-out)
allfleet_measured = compute_virtual_irradiance(pivot_dc, cap_per_inv, f_therm_measured, leave_one_out=False)
# C: Thermal Fallback: Ambient temperature NOCT model
loio_amb_fallback = compute_virtual_irradiance(pivot_dc, cap_per_inv, f_therm_amb_fallback, leave_one_out=True)
# D: Complete Station Loss: No thermal correction (f_therm = 1.0)
loio_no_temp = compute_virtual_irradiance(pivot_dc, cap_per_inv, f_therm_no_temp, leave_one_out=True)

# Evaluate against g_true repeated for each inverter
g_true_mat = np.tile(g_true, (len(pivot_dc.columns), 1))
valid = ~np.isnan(g_true_mat) & ~np.isnan(loio_measured)

def get_metrics(est, name):
    e = est[valid]
    y = g_true_mat[valid]
    rmse = np.sqrt(mean_squared_error(y, e))
    mae = mean_absolute_error(y, e)
    bias = np.mean(e - y)
    rel_rmse = (rmse / np.mean(y)) * 100.0
    print(f"{name:45s} | RMSE: {rmse:6.2f} W/m² ({rel_rmse:5.2f}%) | MAE: {mae:6.2f} W/m² | Bias: {bias:+6.2f} W/m²")
    return {"Scenario": name, "RMSE_W_m2": rmse, "Rel_RMSE_pct": rel_rmse, "MAE_W_m2": mae, "Bias_W_m2": bias}

results = []
results.append(get_metrics(loio_measured, "LOIO (Measured Module Temp)"))
results.append(get_metrics(allfleet_measured, "All-Fleet Median (Measured Module Temp)"))
results.append(get_metrics(loio_amb_fallback, "LOIO Fallback (Ambient NOCT Proxy)"))
results.append(get_metrics(loio_no_temp, "LOIO Complete Station Loss (No Temp Corr, f=1)"))

df_res1 = pd.DataFrame(results)
df_res1.to_csv(os.path.join(RESULTS_DIR, "table_physics_and_thermal_fallbacks.csv"), index=False)

print("\n" + "=" * 70)
print("EXPERIMENT 2: ERROR BREAKDOWN BY OPERATING CONDITION")
print("=" * 70)

# Conditions based on g_true, ramp rate, clipping
y_all = g_true_mat[valid]
e_all = loio_measured[valid]

# Ramp rate: diff of g_true over 15 min
g_ramp = np.abs(np.diff(g_true, prepend=g_true[0]))
g_ramp_mat = np.tile(g_ramp, (len(pivot_dc.columns), 1))[valid]

# Average AC power across inverters
ac_pivot = test_df.pivot(index='DATE_TIME', columns='SOURCE_KEY', values='AC_POWER')
p_ac_mat = ac_pivot.values.T[valid]

cond_masks = {
    "All Conditions": np.ones_like(y_all, dtype=bool),
    "Low Irradiance (G < 200 W/m²)": (y_all < 200),
    "Mid Irradiance (200 <= G <= 800 W/m²)": (y_all >= 200) & (y_all <= 800),
    "High Irradiance (G > 800 W/m²)": (y_all > 800),
    "Stable Irradiance (|ΔG| <= 50 W/m²/15m)": (g_ramp_mat <= 50),
    "Ramping Irradiance (|ΔG| > 50 W/m²/15m)": (g_ramp_mat > 50),
    "Near Inverter Clipping (P_ac >= 0.95 Peak)": (p_ac_mat >= (0.95 * 1410.95)),
}

cond_results = []
for c_name, c_mask in cond_masks.items():
    if np.sum(c_mask) == 0:
        continue
    y_sub = y_all[c_mask]
    e_sub = e_all[c_mask]
    rmse = np.sqrt(mean_squared_error(y_sub, e_sub))
    mae = mean_absolute_error(y_sub, e_sub)
    bias = np.mean(e_sub - y_sub)
    rel_rmse = (rmse / np.mean(y_sub)) * 100.0 if np.mean(y_sub) > 0 else 0.0
    n_pts = len(y_sub)
    print(f"{c_name:42s} (N={n_pts:5d}) | RMSE: {rmse:6.2f} W/m² ({rel_rmse:5.2f}%) | MAE: {mae:6.2f} W/m² | Bias: {bias:+6.2f} W/m²")
    cond_results.append({
        "Condition": c_name,
        "N_Samples": n_pts,
        "RMSE_W_m2": rmse,
        "Rel_RMSE_pct": rel_rmse,
        "MAE_W_m2": mae,
        "Bias_W_m2": bias
    })

df_cond = pd.DataFrame(cond_results)
df_cond.to_csv(os.path.join(RESULTS_DIR, "table_error_by_condition.csv"), index=False)
print("\nSaved both tables to", RESULTS_DIR)
