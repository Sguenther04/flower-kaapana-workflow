import flwr as fl
import os
import json
import torch
from torch.utils.data import DataLoader
import numpy as np
from torch.utils.data import DataLoader
from utils.model_utils import Net, get_weights, set_weights, evaluate_with_cm, get_train_transforms, get_eval_transforms
from utils.train_utils import FedProxPenalty, trainf
from flwr.client import NumPyClient
from datasets import load_from_disk

CLIENT_ID = int(os.environ.get("CLIENT_ID", 0))

WORKFLOWDIR = os.environ.get("WORKFLOW_DIR","/no_workflow_dir")
INPUTDIR  = os.path.join(WORKFLOWDIR,os.environ.get("OPERATOR_IN_DIR", "kein_input_gefunden"))

class FlowerClient(NumPyClient):
    def __init__(self, model, trainloader, valloader, num_classes, device):
        super().__init__()
        self.model = model
        self.trainloader = trainloader
        self.valloader = valloader
        self.device = device
        self.num_classes = num_classes

    def fit(self, parameters, config):
        """Train a model using as starting point the parameters sent by the ServerApp.
        Then, communicate the weights of the locally-updated model back to the
        ServerApp.
        """

        algo   = str(config.get("algorithm", "fedavg")).lower()
        mu     = float(config.get("proximal-mu", 0.01))
        epochs = int(config.get("local-epochs", 1))
        lr     = float(config.get("lr", 0.01))

        set_weights(self.model, parameters)
        global_params = {name: p.detach().clone()
                 for name, p in self.model.named_parameters()}
        regularizer = FedProxPenalty(global_params, mu) if (algo == "fedprox" and mu > 0) else None 
        loss = trainf(self.model,self.trainloader,epochs ,lr ,self.device, regularizer)

        return (
            get_weights(self.model),  # Return parameters of the locally-updated model
            len(
                self.trainloader.dataset
            ),  # Training examples used (needed sometimes for aggregation)
            {
                "train_loss":loss,
            },  # Communicate metrics
        )

    def evaluate(self, parameters, config):
        """Evaluate the global model weights using the local validation set."""
        set_weights(self.model, parameters)
        loss, metrics, cm = evaluate_with_cm(self.model, self.valloader, self.device, self.num_classes)
        metrics["cm_json"] = json.dumps(cm.astype(np.int64).tolist())
        return loss, len(self.valloader.dataset), metrics
#wo soll ich das setzen:
server_address = os.environ.get("FLOWER_SERVER", "flower-server:8080")

if __name__ == "__main__":
    """A function that returns a Client."""
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"INPUTDIR: {INPUTDIR}")

    model = Net().to(device)
    data_path = os.path.join(INPUTDIR, f"part_{CLIENT_ID}")

    with open(os.path.join(INPUTDIR, "num_classes.txt")) as f:
        num_classes = int(f.read().strip())
   
    client_partition = load_from_disk(data_path)
    split = client_partition.train_test_split(test_size=0.2, seed=42)

    train_data = split["train"].with_transform(get_train_transforms())
    validation_data = split["test"].with_transform(get_eval_transforms())

    trainloader      = DataLoader(train_data, batch_size=64, shuffle=True)
    validationloader = DataLoader(validation_data, batch_size=64, shuffle=False)
    print(f"client data size: {len(client_partition)} samples, ")
    
    # Start Flower client
    fl.client.start_client(
            server_address = server_address,
            client=FlowerClient(model, trainloader, validationloader, num_classes, device).to_client(), 
            grpc_max_message_length = 1024*1024*1024
    )

