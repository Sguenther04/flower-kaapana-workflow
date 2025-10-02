import os
import logging
from datasets import load_from_disk
from flwr_datasets.partitioner import DirichletPartitioner

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

WORKFLOWDIR = os.environ.get("WORKFLOW_DIR","/no_workflow_dir")
DATADIR = os.environ.get("MEDMNIST_BASE", "/opt/flwr/data/medmnist/tissuemnist")
OUTPUTDIR = os.path.join(WORKFLOWDIR, os.environ.get("OPERATOR_OUT_DIR", "kein_output_gefunden"))

def ensure_dir(p):
    os.makedirs(p, exist_ok=True)
    return p

def load_data(num_partitions: int, alpha: float = 0.1, seed: int = 42):
    """
    Lädt den bereits lokal gespeicherten Basis-Datensatz (train split),
    partitioniert ihn (Dirichlet Non-IID) und gibt die gewünschte Partition zurück.
    Zusätzlich wird die Partition im Shared Volume persistiert.
    """
    # 1) Basis-Split lokal laden (kein Internet!)
    train = load_from_disk(os.path.join(DATADIR, "train"))
    test = load_from_disk(os.path.join(DATADIR, "test"))
    test.save_to_disk(ensure_dir(os.path.join(OUTPUTDIR, "test")))


    num_classes = train.features["label"].num_classes
    with open(os.path.join(OUTPUTDIR, "num_classes.txt"), "w") as f:
        f.write(str(num_classes))

    # 2) Partitioner erstellen und Dataset zuweisen
    partitioner = DirichletPartitioner(
        num_partitions=num_partitions,
        partition_by="label",
        alpha=alpha,
        seed=seed,
    )
    partitioner.dataset = train

    for i in range(num_partitions):
        target_dir = ensure_dir(os.path.join(OUTPUTDIR, f"part_{i}"))
        part = partitioner.load_partition(i)
        part.save_to_disk(target_dir)
        logger.info(f"Saved partition {i} with {len(part)} samples to {target_dir}")



if __name__ == "__main__":
    # Beispielwerte via ENV
    print(f"Outputdir: {OUTPUTDIR}")
    npar = int(os.environ.get("NUM_PARTITIONS", "2"))
    alpha = float(os.environ.get("DIRICHLET_ALPHA", "1.0"))
    seed  = int(os.environ.get("DATASPLIT_SEED", "42"))

    part = load_data(npar, alpha=alpha, seed=seed)
