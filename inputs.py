"""Load just the versioned research inputs. No credentials or raw records in outputs."""
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile
import subprocess

DATASET = "olistbr/brazilian-ecommerce"
VERSION = 2
INPUTS = {
    "olist_order_items_dataset.csv": "0bc4d068c4fe38cbb01bd90e8746e3c613fe7b4baef75fab7b0e329701c3e279",
    "olist_order_reviews_dataset.csv": "012b61c7593e34f51fa614efdf802b9c7056ce6aae5307ddb93236e7cfc797d7",
    "olist_orders_dataset.csv": "8df58ef3d2d7e9944010f7beecd9b75367f5588ec6e3c91cec19ae3345ef9ecf",
    "olist_products_dataset.csv": "3e6569628a17fbc75fd206ee357b59e20364b9afa90f5b6cd5b4d624c58aa9cc"
}


def check_inputs(folder):
    for name, expected in INPUTS.items():
        if sha256((folder / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Unexpected data version for {name}. Use {DATASET} v{VERSION}.")
    return folder


def data_folder():
    """Prefer the attached, read-only Kaggle dataset. Verify the local copy otherwise."""
    root = Path("/kaggle/input")
    if root.is_dir():
        matches = [p.parent for p in root.rglob(next(iter(INPUTS)))
                   if all((p.parent / name).is_file() for name in INPUTS)]
        if len(matches) != 1:
            raise FileNotFoundError(f"Attach exactly one copy of {DATASET} v{VERSION} in Add Input.")
        return check_inputs(matches[0])
    return check_inputs(Path("data"))


def prepare_local(folder=Path("data")):
    """Download the public Kaggle ZIP locally, allowlisting the required filenames."""
    folder.mkdir(exist_ok=True, parents=True)
    if not all((folder / name).is_file() for name in INPUTS):
        archive = folder / "raw.zip"
        if not archive.exists():
            url = f"https://www.kaggle.com/api/v1/datasets/download/{DATASET}?datasetVersionNumber={VERSION}"
            payload = subprocess.check_output(["curl", "--fail", "--silent", "--show-error",
                                               "--location", "--max-time", "300", url])
            from io import BytesIO
            archive = BytesIO(payload)
        with ZipFile(archive) as z:
            for name, digest in INPUTS.items():
                dest = folder / name
                if not dest.exists():
                    blob = z.read(name)
                    if sha256(blob).hexdigest() != digest:
                        raise ValueError(f"Kaggle content mismatch for {name}")
                    with dest.open("xb") as target:
                        target.write(blob)
    return check_inputs(folder)


if __name__ == "__main__":
    print("Verified", DATASET, "version", VERSION, "in", prepare_local())
