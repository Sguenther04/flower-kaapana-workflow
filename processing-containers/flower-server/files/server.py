import flwr as fl
import os
import json
from typing import Callable, List, Optional, Tuple
from dataclasses import dataclass
from flwr.common import ndarrays_to_parameters, Metrics
from flwr.server.strategy import Strategy, FedAvg, FedProx, FedAdam
import torch
from torch.utils.data import DataLoader
import numpy as np
from torch.utils.data import DataLoader
from utils.model_utils import Net, get_weights, set_weights, metrics_from_cm, evaluate_with_cm, get_train_transforms
from utils.write_csv import append_csv_row, make_format_wide
from datasets import load_from_disk

CURRENT_ROUND = 0

@dataclass
class StrategyCfg:
    name: str = "fedavg"            # "fedavg", "fedprox", "fedavgm", "fedadam"
    min_clients: int = 2
    fraction_fit: float = 1.0
    fraction_evaluate: float = 1.0
    client_lr: float = 0.01
    local_epochs: int = 1
    proximal_mu: float = 0.1        # FedProx
    server_lr: float = 0.01         # FedAdam (alias: eta)
    beta1: float = 0.9              # FedAdam
    beta2: float = 0.99             # FedAdam

WORKFLOWDIR = os.environ.get("WORKFLOW_DIR","/no_workflow_dir")
INPUTDIR  = os.path.join(WORKFLOWDIR,os.environ.get("OPERATOR_IN_DIR", "kein_input_gefunden"))
OUTPUTDIR = os.path.join(WORKFLOWDIR, os.environ.get("OPERATOR_OUT_DIR", "kein_output_gefunden"))
BATCHDIR = os.environ.get("BATCH_DIR", "kein_batchdir_gefunden")

FLSTRATEGY = os.environ.get("FL_ALGORITHM", "fedavg")
NUM_ROUNDS = int(os.environ.get("NUM_ROUNDS", 3))
NUM_CLIENTS = int(os.environ.get("FL_NUM_CLIENTS", 2))
CLIENT_LR = float(os.environ.get("CLIENT_LR", 0.001))
LOCAL_EPOCHS = int(os.environ.get("LOCAL_EPOCHS", 1))
PROXIMAL_MU = float(os.environ.get("PROXIMAL_MU", 0.1))
SERVER_LR = float(os.environ.get("SERVER_LR", 0.001))
BETA1 = float(os.environ.get("BETA1", 0.9))
BETA2 = float(os.environ.get("BETA2", 0.99))

def make_strategy(
    cfg: StrategyCfg,
    *,
    initial_parameters=None,
    on_fit_config_fn: Optional[Callable[[int], dict]] = None,
    on_evaluate_config_fn: Optional[Callable[[int], dict]] = None,
    evaluate_fn: Optional[Callable] = None,
    fit_metrics_aggregation_fn: Optional[Callable[[List[Tuple[int, Metrics]]], Metrics]] = None,
    evaluate_metrics_aggregation_fn: Optional[Callable[[List[Tuple[int, Metrics]]], Metrics]] = None,
) -> Strategy:

    common = dict(
        fraction_fit=cfg.fraction_fit,
        fraction_evaluate=cfg.fraction_evaluate,
        initial_parameters=initial_parameters,
        min_fit_clients=cfg.min_clients,
        min_available_clients=cfg.min_clients,
        min_evaluate_clients=cfg.min_clients,
        on_fit_config_fn=on_fit_config_fn,
        on_evaluate_config_fn=on_evaluate_config_fn,
        evaluate_fn=evaluate_fn,
        fit_metrics_aggregation_fn=fit_metrics_aggregation_fn,
        evaluate_metrics_aggregation_fn=evaluate_metrics_aggregation_fn,
    )

    name = cfg.name.lower()
    if name == "fedprox":
        return FedProx(proximal_mu=cfg.proximal_mu, **common)
    
    if name == "fedadam":
        return FedAdam(eta=cfg.server_lr, eta_l=cfg.client_lr, beta_1=cfg.beta1, beta_2=cfg.beta2,tau=1e-9 ,**common)
    # Default
    return FedAvg(**common)

def get_evaluate_fn(testloader, device, model, num_classes):
    """Return a callback that evaluates the global model."""
    def evaluate(server_round, parameters_ndarrays, config):
        """Evaluate global model using provided centralised testset."""
        global CURRENT_ROUND
        
        set_weights(model, parameters_ndarrays)
        model.to(device)
        loss, metrics, _ = evaluate_with_cm(model, testloader, device, num_classes=num_classes)
        result_path= os.path.join(OUTPUTDIR, "server_central_eval.csv")

        append_csv_row(result_path, {
            "round": CURRENT_ROUND,
            "accuracy": metrics["accuracy"],
            "f1_macro": metrics["f1_macro"],
            "precision_macro": metrics["precision_macro"],
            "recall_macro": metrics["recall_macro"],
            "loss": metrics["loss"],
            })
        if (NUM_ROUNDS == CURRENT_ROUND):
            make_format_wide(result_path, os.path.join(OUTPUTDIR, "server_central_eval_wide.csv"))
        return loss, metrics

    return evaluate

def  make_on_fit_config(cfg: StrategyCfg):
    """Return a callback to configure the next round of training."""
    def on_fit_config(server_round: int) -> dict:
        """Adjusts learning rate based on current round."""
        global CURRENT_ROUND
        CURRENT_ROUND = server_round
        lr = cfg.client_lr
        local_epochs = cfg.local_epochs
        return {"lr": lr, 
                "local-epochs": local_epochs, 
                "algorithm": cfg.name, 
                "proximal_mu": cfg.proximal_mu
                }
    return on_fit_config

def weighted_average(metrics: List[Tuple[int, Metrics]]) -> Metrics:
    """
    Aggregiert exakte globale Metriken aus der SUMME der Confusion-Matrizen.
    Zusätzlich (optional) Loss exakt aus loss_sum/num_examples.
    """
    # 1) Summe der Confusion-Matrizen
    cm_sum = None
    total = 0
    loss_sum = 0.0
    have_loss_sum = False

    for n, m in metrics:
        total += n
        # cm_json einlesen
        if "cm_json" in m:
            cm_i = np.array(json.loads(m["cm_json"]), dtype=np.int64)
            cm_sum = cm_i if cm_sum is None else (cm_sum + cm_i)
        # optional exakter Loss
        if "loss_sum" in m:
            loss_sum += float(m["loss_sum"])
            have_loss_sum = True
    agggregated_metrics = {}
    if cm_sum is not None:
        agggregated_metrics.update(metrics_from_cm(cm_sum))
    if have_loss_sum and total > 0:
        agggregated_metrics["loss"] = loss_sum / total
    else:
        # Fallback: gewichtetes Mittel der reported avg-loss
        if total > 0:
            loss_w = sum(float(m.get("loss", 0.0)) * n for n, m in metrics) / total
            agggregated_metrics["loss"] = float(loss_w)
    result_path= os.path.join(OUTPUTDIR, "server_distributed_eval.csv")

    append_csv_row(result_path, {
            "round": CURRENT_ROUND,
            "accuracy": agggregated_metrics["accuracy"],
            "f1_macro": agggregated_metrics["f1_macro"],
            "precision_macro": agggregated_metrics["precision_macro"],
            "recall_macro": agggregated_metrics["recall_macro"],
            "loss": agggregated_metrics["loss"],
            })
    
    print(f"R{CURRENT_ROUND}")

    if (NUM_ROUNDS == CURRENT_ROUND):
            print(f"Make wide format file: {os.path.join(OUTPUTDIR, 'server_distributed_eval_wide.csv')}")
            make_format_wide(in_csv=result_path,out_csv= os.path.join(OUTPUTDIR, "server_distributed_eval_wide.csv"))

    return agggregated_metrics

if __name__ == "__main__":
    """A function that creates the components for a ServerApp."""
   
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"INPUTDIR: {INPUTDIR}")
    print(f"Batchdir: {BATCHDIR}")
    # Initialize model parameters 
    model = Net().to(device)
    ndarrays = get_weights(model)
    parameters = ndarrays_to_parameters(ndarrays)

    testset = load_from_disk(os.path.join(INPUTDIR, "test"))
    print(testset.column_names)
    num_classes = len(set(testset["label"]))
    testloader = DataLoader(testset.with_transform(get_train_transforms()), batch_size=32)
    print(f"Testset size: {len(testset)} samples, {num_classes} classes")

    cfg = StrategyCfg(
        name=FLSTRATEGY,
        min_clients=NUM_CLIENTS,
        client_lr=CLIENT_LR,
        local_epochs=LOCAL_EPOCHS,
        proximal_mu=PROXIMAL_MU, 
        server_lr=SERVER_LR,
        beta1=BETA1,
        beta2=BETA2,
    )
    print(f"Using strategy: {cfg}")
    strategy = make_strategy(
        cfg,
        initial_parameters=parameters,
        evaluate_metrics_aggregation_fn=weighted_average,
        fit_metrics_aggregation_fn=None,
        on_fit_config_fn=make_on_fit_config(cfg),
        evaluate_fn=get_evaluate_fn(testloader, device=device,model=model,num_classes=num_classes),
    )
    
    fl.server.start_server(
        server_address="0.0.0.0:8080",
        config=fl.server.ServerConfig(num_rounds=NUM_ROUNDS),
        grpc_max_message_length=1024*1024*1024,
        strategy=strategy,
    )
