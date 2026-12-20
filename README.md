# Peer-Referenced Virtual Irradiance Sensing for Pyranometer Health Monitoring in Utility-Scale PV Plants

Official research scripts, empirical benchmarks, and interactive browser simulator accompanying our manuscript:

> **Peer-Referenced Virtual Irradiance Sensing for Pyranometer Health Monitoring in Utility-Scale PV Plants**  
> Sai Nikhil Vukka & Prof. Sengottaiyan Shanmugan  
> Department of ECE & Department of Physics / Integrated Research and Development (IRD), KLEF

---

## Core Idea (In Brief)

Utility-scale solar plants depend on physical plane-of-array (POA) irradiance sensors (pyranometers and silicon reference cells) for Performance Ratio monitoring and operational auditing. However, outdoor sensors experience calibration drift, soiling accumulation, and communication dropouts.

Conventional virtual pyranometers invert an inverter's **own** output to reconstruct irradiance—introducing severe **self-inclusion bias** (when an inverter trips or suffers a string disconnect, the estimator falsely infers near-zero irradiance, hiding hardware failures).

This repository implements a **Leave-One-Inverter-Out (LOIO)** peer-referenced virtual irradiance sensing framework strictly at lead time $h=0$:
- Excludes target inverter $i$ and reconstructs POA irradiance from contemporaneous peers ($\hat{G}_{-i}(t)$) via spatial median consensus.
- Incorporates semiconductor junction thermal derating ($\gamma_{P_{\text{mp}}}$), a Faiman thermodynamic fallback when thermocouples fail, and MPPT clipping censoring ($P_{\text{ac}} \ge 0.995\,P_{\text{ac,rated}}$).
- Cuts irradiance reconstruction RMSE by **38.0%** compared with uncorrected DC inversion (`23.78 W/m²` vs. `38.36 W/m²` on Dataset A).
- Isolates field sensor open-circuits, saturation spikes, and injected calibration drift ($\ge 5\%$) while keeping cloud-ramp false alarms below `1.2%`.

---

## Repository Structure

```text
Solar_Sense_Source_Code/
├── scripts/
│   ├── evaluate_physics_and_fallbacks.py       # Thermal physics ablation & Faiman fallback
│   ├── run_six_arm_benchmark.py                # Causal 6-arm outage benchmark (Dataset A)
│   ├── run_task6_kaggle_repairs.py             # Dataset A 10x DC scaling repair & replication
│   ├── run_9069_comprehensive_benchmark.py     # Dataset B (NREL System 9069) 40-inverter benchmark
│   └── audit_and_31_inverter_benchmark.py      # System 9069 fleet audit & gamma sensitivity
├── simulator/
│   └── SolarSense_Interactive_Simulator.html   # Standalone browser physics & fault simulator
├── results/                                    # Aggregate summary CSV tables from experiments
├── requirements.txt
├── LICENSE                                     # MIT License (code only)
└── README.md
```

---

## Datasets & Licensing Note

Raw SCADA telemetry CSVs are **not** redistributed in this MIT-licensed code repository due to file size limits (`>2.4 GB` total) and upstream dataset licensing terms:

1. **Dataset A (Tropical Monsoon Utility Plants, India — 50 MW, 2×22 Inverters):**  
   Publicly hosted on Kaggle (*Solar Power Generation Data*, licensed under **CC BY-NC-SA 4.0**). Place `Plant_1_Generation_Data.csv`, `Plant_1_Weather_Sensor_Data.csv`, `Plant_2_Generation_Data.csv`, and `Plant_2_Weather_Sensor_Data.csv` locally before running the Dataset A scripts.
2. **Dataset B (NREL PVDAQ System 9069 — Simon Solar Farm, Social Circle, GA, 40 Inverters):**  
   Publicly available from the U.S. DOE / NREL PV Data Acquisition (PVDAQ) open repository (`System ID 9069`).

---

## Quick Start

```bash
# 1. Create and activate environment
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 2. Update DATA_DIR / RAW_DIR paths in scripts/ to match your local CSV directory, then run:
python scripts/evaluate_physics_and_fallbacks.py
python scripts/run_six_arm_benchmark.py
python scripts/run_9069_comprehensive_benchmark.py

# 3. Open the zero-dependency interactive simulator in your browser:
xdg-open simulator/SolarSense_Interactive_Simulator.html
```

---

## License

All source code in this repository is released under the **MIT License** (see [`LICENSE`](LICENSE)). Upstream datasets remain governed by their respective licenses (Kaggle CC BY-NC-SA 4.0; NREL PVDAQ Open Data).
