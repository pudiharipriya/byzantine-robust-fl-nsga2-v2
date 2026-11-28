import qrcode, pathlib, sys

repo_url = "https://github.com/pudiharipriya/byzantine-robust-fl-nsga2"
out_path = pathlib.Path(r"C:/Users/pudiharipriya/OneDrive/Desktop/btp-1/poster/repo_qr.png")
img = qrcode.make(repo_url)
out_path.parent.mkdir(parents=True, exist_ok=True)
img.save(out_path)
print(f"QR code saved to {out_path}")
