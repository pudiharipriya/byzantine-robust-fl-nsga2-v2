# Byzantine-Robust Federated Learning with NSGA-II Multi-Objective Optimization

## Overview
This repository contains the source code, experiment results, and the academic poster for the **BTP project** titled *"Byzantine-Robust Federated Learning with NSGA-II Multi-Objective Optimization"* carried out by **Pudi Haripriyadharshini** (Roll No. TBD) at the Department of Computer Science and Engineering, SECS, IIT Bhubaneswar, under the supervision of **[Supervisor Name]**.

The project explores robust aggregation mechanisms against Byzantine attacks in federated learning and applies NSGA‑II multi‑objective optimization with a TOPSIS‑based compromise solution selection.

## Repository Structure
```
.
├─ aggregation/            # Aggregation algorithms (FedAvg, Krum, etc.)
├─ attacks/                # Byzantine attack implementations
├─ nsga2/                  # NSGA‑II optimizer and utility scripts
├─ utils/                  # Data loading, preprocessing, evaluation
├─ experiments/            # Scripts for baseline and NSGA‑II experiments
├─ results/                # JSON results, plots, and artefacts
│   ├─ cifar10/            # CIFAR‑10 experiment outputs
│   └─ healthcare/         # Healthcare dataset experiment outputs
├─ poster/                 # Poster PDF and assets (QR code, images)
│   ├─ btp_poster.pdf      # Final printable poster (42" × 21" landscape)
│   └─ repo_qr.png         # QR code linking to this GitHub repo
├─ README.md               # **This file**
└─ requirements.txt        # Python dependencies
```

## Getting Started
1. **Clone the repository**:
   ```bash
   git clone https://github.com/pudiharipriya/byzantine-robust-fl-nsga2-v2.git
   cd byzantine-robust-fl-nsga2-v2
   ```
2. **Create a virtual environment and install dependencies**:
   ```bash
   python -m venv venv
   source venv/bin/activate   # on Windows: venv\Scripts\activate
   pip install -r requirements.txt
   ```
3. **Run experiments** (examples):
   ```bash
   python run_cifar10_corrected.py   # CIFAR‑10 baseline & NSGA‑II runs
   python run_nsga2_evidence.py     # NSGA‑II evidence generation
   ```
4. **Generate the poster** (if you update the QR code or figures):
   ```bash
   python -u poster/create_poster.py
   ```

## Results
Key results are stored under `results/`:
- `cifar10/metrics/` – accuracy, macro‑F1, and other metrics for CIFAR‑10 experiments.
- `healthcare/` – analogous results for the healthcare dataset.
- `nsga2/` – Pareto front JSON files (`*_pareto_solutions.json`).

All figures used in the poster (accuracy vs. rounds, Pareto front plots, robustness charts) are also available in the `results/` sub‑folders.

## Poster
The final poster PDF (`poster/btp_poster.pdf`) follows the IIT Bhubaneswar poster guidelines (42" × 21" landscape). A QR code (`poster/repo_qr.png`) links back to this repository.

## Citation
If you reuse any part of this work, please cite:
```
Haripriyadharshini P., et al. "Byzantine-Robust Federated Learning with NSGA‑II Multi‑Objective Optimization", BTP project, IIT Bhubaneswar, 2026.
```

---
*This repository is provided for academic purposes. No commercial use is intended.*