from datetime import timedelta
from kaapana.operators.KaapanaBaseOperator import KaapanaBaseOperator
from kaapana.blueprints.kaapana_global_variables import DEFAULT_REGISTRY, KAAPANA_BUILD_VERSION
import os


class FlowerClientOperator(KaapanaBaseOperator):
    def __init__(
        self,
        dag,
        client_id: int,
        name="flower-client",
        #execution time nochmal überprüfen 
        execution_timeout=timedelta(minutes=30),
        extra_env: dict | None = None,
        *args,
        **kwargs,
    ):
        # Default-ENV zusammenstellen
        env = {
            "FLOWER_SERVER": "flower-server:8080",
            "CLIENT_ID": str(client_id),
        }
        # vom Aufrufer mitgebrachte ENV-Werte übernehmen/überschreiben
        if extra_env:
            env.update(extra_env) 


        super().__init__(
            dag=dag,
            name=name,
            image=f"{DEFAULT_REGISTRY}/flower-client:{KAAPANA_BUILD_VERSION}",
            image_pull_secrets=["registry-secret"],
            labels={"app": "flower-client"},
            env_vars=env,
            execution_timeout=execution_timeout,
            *args,
            **kwargs,
        )
