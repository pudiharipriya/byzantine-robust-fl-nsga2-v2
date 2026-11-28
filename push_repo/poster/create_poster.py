import os
from reportlab.lib.pagesizes import landscape, inch
from reportlab.pdfgen import canvas
from reportlab.lib import colors
from reportlab.lib.utils import ImageReader

# Paths
BASE_DIR = r"C:\\Users\\pudiharipriya\\OneDrive\\Desktop\\btp-1"
POSTER_DIR = os.path.join(BASE_DIR, "poster")
OUTPUT_PDF = os.path.join(POSTER_DIR, "btp_poster.pdf")
OUTPUT_PNG = os.path.join(POSTER_DIR, "btp_poster_preview.png")

# Load data from JSON files
import json
with open(os.path.join(BASE_DIR, "results", "cifar10", "metrics", "cifar10_experiment_results.json"), "r") as f:
    cifar_data = json.load(f)
with open(os.path.join(BASE_DIR, "results", "healthcare", "metrics", "healthcare_experiment_results.json"), "r") as f:
    health_data = json.load(f)

# Helper to format metric table rows
def format_row(name, metric_dict, key):
    val = metric_dict.get(key, "-")
    if isinstance(val, float):
        return f"{name}: {val:.4f}"
    return f"{name}: {val}"

# Start PDF canvas
c = canvas.Canvas(OUTPUT_PDF, pagesize=landscape((42*inch, 21*inch)))
width, height = landscape((42*inch, 21*inch))
margin = 0.5*inch
y = height - margin

# Header
c.setFont("Helvetica-Bold", 36)
title = "Byzantine-Robust Federated Learning with NSGA-II Multi-Objective Optimization"
c.drawCentredString(width/2, y, title)
y -= 0.8*inch
c.setFont("Helvetica", 24)
subtitle = "Pudi Haripriyadharshini   |   Roll No.: [placeholder]   |   Dept. of CSE, SECS, IIT Bhubaneswar"
c.drawCentredString(width/2, y, subtitle)
y -= 0.5*inch
c.setFont("Helvetica", 20)
supervisor = "Supervisor: [placeholder]"
c.drawCentredString(width/2, y, supervisor)

y -= inch

# Section titles style
section_font = "Helvetica-Bold"
section_size = 28
c.setFont(section_font, section_size)

# 1. Motivation and Problem Statement
c.drawString(margin, y, "1. Motivation and Problem Statement")
y -= 0.4*inch
c.setFont("Helvetica", 14)
motivation = [
    "Federated Learning (FL) enables collaborative model training across decentralized devices while keeping raw data local.",
    "Byzantine attacks (e.g., sign‑flipping) corrupt model updates, drastically reducing accuracy and robustness.",
    "Robust aggregation (Median, Trimmed Mean, Krum) mitigates malicious updates but often sacrifices utility.",
    "Multi‑objective optimization (NSGA‑II) allows simultaneous trade‑off between model robustness, communication overhead, and attacked validation performance."
]
for line in motivation:
    c.drawString(margin+0.2*inch, y, line)
    y -= 0.25*inch

y -= 0.2*inch

# 2. Algorithms / Architecture / Methodology
c.setFont(section_font, section_size)
c.drawString(margin, y, "2. Algorithms / Architecture / Methodology")
y -= 0.4*inch
c.setFont("Helvetica", 14)
# Architecture diagram placeholder – we embed an image if exists
arch_path = os.path.join(BASE_DIR, "results", "cifar10", "graphs", "cifar10_algorithm_comparison.png")
if os.path.exists(arch_path):
    img = ImageReader(arch_path)
    img_width, img_height = img.getSize()
    scale = min((width-2*margin)/img_width, 2.5*inch/img_height)
    c.drawImage(img, margin, y-2.5*inch, width=img_width*scale, height=img_height*scale)
    y -= (2.5*inch + 0.2*inch)
else:
    c.drawString(margin, y, "[Architecture diagram will be placed here]")
    y -= 0.5*inch

c.drawString(margin, y, "Key components:")
y -= 0.3*inch
components = [
    "- FL system with honest and Byzantine clients (sign‑flipping attack).",
    "- Aggregation algorithms: FedAvg, Coordinate‑wise Median, Trimmed Mean, Krum.",
    "- NSGA‑II (pop=12, generations=3) optimizes: (1) negative attacked Macro‑F1, (2) performance degradation, (3) communication overhead (KB).",
    "- Genuine TOPSIS selects the final configuration from the Pareto front.",
    "- Final configuration trained for 30 communication rounds and evaluated on 501 test images."
]
for line in components:
    c.drawString(margin+0.2*inch, y, line)
    y -= 0.22*inch

y -= 0.2*inch

# 3. Results / Observations
c.setFont(section_font, section_size)
c.drawString(margin, y, "3. Results / Observations")
y -= 0.4*inch
c.setFont("Helvetica", 14)
# Healthcare results summary
c.drawString(margin, y, "Healthcare Dataset (binary classification)")
y -= 0.3*inch
hc = health_data["baseline_test_metrics"]
for alg in ["fedavg", "median", "trimmed_mean", "krum"]:
    m = hc[alg]
    line = f"{alg.upper():12s} – Accuracy: {m['accuracy']:.3f}, Macro‑F1: {m['macro_f1']:.3f}"
    c.drawString(margin+0.2*inch, y, line)
    y -= 0.22*inch
# Optimized NSGA‑II on healthcare (already trained fully)
opt_hc = health_data["nsga2_optimized_test_metrics"]
line = f"NSGA‑II Optimized – Accuracy: {opt_hc['accuracy']:.3f}, Macro‑F1: {opt_hc['macro_f1']:.3f}"
c.drawString(margin+0.2*inch, y, line)
y -= 0.4*inch

# CIFAR‑10 baseline table (show macro_f1)
c.drawString(margin, y, "CIFAR‑10 Baseline (30 rounds)")
y -= 0.3*inch
cif = cifar_data["baseline_test_metrics"]
for alg in ["fedavg", "median", "trimmed_mean", "krum"]:
    m = cif[alg]
    line = f"{alg.upper():12s} – Accuracy: {m['accuracy']:.3f}, Macro‑F1: {m['macro_f1']:.3f}"
    c.drawString(margin+0.2*inch, y, line)
    y -= 0.22*inch

# NSGA‑II optimized result
opt = cifar_data["nsga2_optimized_test_metrics"]
line = f"NSGA‑II Optimized – Accuracy: {opt['accuracy']:.3f}, Macro‑F1: {opt['macro_f1']:.3f}"
c.drawString(margin+0.2*inch, y, line)
y -= 0.3*inch

# Show Pareto front image if available
pareto_path = os.path.join(BASE_DIR, "results", "cifar10", "graphs", "cifar10_pareto_front_2d.png")
if os.path.exists(pareto_path):
    img = ImageReader(pareto_path)
    iw, ih = img.getSize()
    scale = min((width-2*margin)/iw, 3*inch/ih)
    c.drawImage(img, margin, y-3*inch, width=iw*scale, height=ih*scale)
    y -= (3*inch + 0.2*inch)
else:
    c.drawString(margin, y, "[Pareto front plot]")
    y -= 0.5*inch

# Additional graphs (accuracy/loss)
acc_path = os.path.join(BASE_DIR, "results", "cifar10", "graphs", "cifar10_accuracy_vs_rounds.png")
loss_path = os.path.join(BASE_DIR, "results", "cifar10", "graphs", "cifar10_loss_vs_rounds.png")
for gp in [acc_path, loss_path]:
    if os.path.exists(gp):
        img = ImageReader(gp)
        iw, ih = img.getSize()
        scale = min((width-2*margin)/iw, 2*inch/ih)
        c.drawImage(img, margin, y-2*inch, width=iw*scale, height=ih*scale)
        y -= (2*inch + 0.2*inch)

# 4. Plans for Next Phase
c.setFont(section_font, section_size)
c.drawString(margin, y, "4. Plans for Next Phase")
y -= 0.4*inch
c.setFont("Helvetica", 14)
plans = [
    "- Extend experiments to larger population sizes and more generations.",
    "- Evaluate additional Byzantine strategies (label‑flipping, model‑poisoning).",
    "- Incorporate differential privacy to study privacy‑utility trade‑offs.",
    "- Deploy the pipeline on a real‑world edge testbed and collect latency statistics.",
    "- Explore alternative multi‑objective algorithms (MOEA/D, SPEA2) for faster convergence."
]
for line in plans:
    c.drawString(margin+0.2*inch, y, line)
    y -= 0.22*inch

y -= 0.2*inch

# 5. References & QR Code (if repo URL available)
c.setFont(section_font, section_size)
c.drawString(margin, y, "5. References & QR Code")
y -= 0.4*inch
c.setFont("Helvetica", 12)
refs = [
    "[1] K. McMahan et al., ‘Communication‑Efficient Learning of Deep Networks from Decentralized Data’, AISTATS 2017.",
    "[2] P. Blanchard et al., ‘Machine Learning with Adversaries: Byzantine Gradient Descent’, NIPS 2017.",
    "[3] K. Deb et al., ‘A Fast and Elitist Multi‑Objective Genetic Algorithm: NSGA‑II’, IEEE TEVC 2002.",
    "[4] H. Hwang & K. Yoon, ‘Methods for Multiple Attribute Decision Making’, Springer 1981."
]
for r in refs:
    c.drawString(margin+0.2*inch, y, r)
    y -= 0.18*inch

# QR code placeholder – user can add if repo URL exists
c.drawString(margin, y, "[QR code for GitHub repository – add manually if available]")

y -= inch

c.showPage()
c.save()

# Generate PNG preview using PyMuPDF (fitz)
import fitz
pdf_doc = fitz.open(OUTPUT_PDF)
page = pdf_doc[0]
zoom = 2  # 200% for clearer preview
mat = fitz.Matrix(zoom, zoom)
pix = page.get_pixmap(matrix=mat)
pix.save(OUTPUT_PNG)
print(f"Poster PDF generated at {OUTPUT_PDF}")
print(f"Preview PNG generated at {OUTPUT_PNG}")
