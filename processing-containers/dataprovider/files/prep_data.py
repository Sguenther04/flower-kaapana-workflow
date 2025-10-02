# prep_data.py
from datasets import load_dataset
import os

BASE = os.environ.get("MEDMNIST_BASE", "/opt/flwr/data/medmnist/tissuemnist")

ds = load_dataset(
    "albertvillanova/medmnist-v2",
    "tissuemnist",
    trust_remote_code=True,   # nur hier (Download-Zeitpunkt) erforderlich
)

os.makedirs(BASE, exist_ok=True)
for split in ds.keys():  # z.B. train/validation/test
    outdir = os.path.join(BASE, split)
    ds[split].save_to_disk(outdir)
    print(f"Saved {split} -> {outdir}")
