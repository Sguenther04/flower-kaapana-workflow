from airflow import DAG
from airflow.utils.dates import days_ago
from airflow.utils.trigger_rule import TriggerRule
from airflow.decorators import task
from datetime import timedelta
from flower_method import FlowerClientOperator, FlowerServerOperator, WaitForServerOperator, DataProviderOperator
from kaapana.operators.LocalWorkflowCleanerOperator import LocalWorkflowCleanerOperator
from kaapana.operators.MinioOperator import MinioOperator

ui_forms = {
    "workflow_form": {
        "type": "object",
        "properties": {
            "fl_algorithm": {
                "title": "FL Aggregation Strategy",
                "type": "string",
                "enum": ["FedAvg", "FedProx", "FedAdam"],
                "default": "FedAvg",
                "description": "Chose the Aggregation Strategy",
            },
            "num_rounds": {
                "title": "Number of Federated Rounds",
                "type": "integer",
                "default": 1,
                "minimum" : 1,
                "maximum" : 100,
                "description": "Chose the number of federated rounds",
            },
            "local_epochs": {
                "title": "Number of Local Epochs",
                "type": "integer",
                "default": 1,
                "minimum" : 1,
                "maximum" : 10,
                "description": "Chose the number of local epochs a client trains before aggregation",
            },
             "client_lr": {
                "title": "Eta for the local Client Optimization",
                "type": "number",
                "default": 0.001,
                "minimum" : 0.0,
                "maximum" : 1.0,
                "description": "Hyperparameter for the local client optimization",
            },
            "dirichlet_alpha": {
                "title": "Alpha for Dirichlet Partitioning",
                "type": "number",
                "default": 1.0,
                "minimum" : 0.0001,
                "maximum" : 100,
                "description": "Chose the grade of non-IID data",
            },
            "datasplit_seed": {
                "title": "Seed for the data split",
                "type": "integer",
                "default": 1.0,
                "minimum" : 0,
                "maximum" : 100,
                "description": "Chose the grade of non-IID data",
            },
            "proximal_mu": {
                "title": "Proximal μ",
                "type": "number",
                "default": 0.1,
                "minimum" : 0.0,
                "maximum" : 1.0,
                "description": "FedProx-Hyperparameter μ",
            },
            "beta1": {
                "title": "Beta 1",
                "type": "number",
                "default": 0.9,
                "minimum" : 0.0,
                "maximum" : 1.0,
                "description": "Hyperparameter for FedAdam",
            },
            "beta2": {
                "title": "Beta 2",
                "type": "number",
                "default": 0.99,
                "minimum" : 0.0,
                "maximum" : 100,
                "description": "Hyperparameter for FedAdam",
            },
            "server_lr": {
                "title": "Eta for Adam Optimization on the server",
                "type": "number",
                "default": 0.001,
                "minimum" : 0.0,
                "maximum" : 1.0,
                "description": "Hyperparameter for FedAdam",
            }
        },
    }
}

#wie soll ich da die args setzen?
args = {
    "ui_forms": ui_forms,
    "ui_visible": True,
    "owner": "kaapana",
    "start_date": days_ago(0),
    "retries": 0,
    "retry_delay": timedelta(seconds=30),
}
#new dag
dag = DAG(
    dag_id='flower-simulation',
    default_args=args,
    schedule_interval=None,
    catchup=False,
)


dataprovider = DataProviderOperator(dag=dag, name="dataprovider",client_num=2)

#server starten
server = FlowerServerOperator(dag=dag, name="flower-server", client_num=2, input_operator=dataprovider)

# Warten bis Server verfügbar
wait = WaitForServerOperator(dag=dag, name="wait-for-server")

# Clients starten
client1 = FlowerClientOperator(dag=dag, name="flower-client-0", client_id=0, input_operator=dataprovider)
client2 = FlowerClientOperator(dag=dag, name="flower-client-1", client_id=1, input_operator=dataprovider)

# Aufräumen
clean = LocalWorkflowCleanerOperator(dag=dag, clean_workflow_dir=True, trigger_rule=TriggerRule.ALL_DONE)

upload_results = MinioOperator(
    dag=dag,
    name="upload-federated-results",
    action="put",
    none_batch_input_operators=[server],
    zip_files=True,
    bucket_name="project-admin",
    minio_prefix="Flower-simulation",
)

dataprovider >> server
dataprovider >> [client1, client2]
wait >> [client1, client2] 
[server, client1, client2] >> upload_results >> clean
