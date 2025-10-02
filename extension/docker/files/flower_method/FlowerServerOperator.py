from datetime import timedelta
from kaapana.operators.KaapanaBaseOperator import KaapanaBaseOperator
from kaapana.blueprints.kaapana_global_variables import (
    DEFAULT_REGISTRY,
    KAAPANA_BUILD_VERSION,
)
class FlowerServerOperator(KaapanaBaseOperator):
     def __init__(
        self,
        dag,
        client_num: int,
        name="flower-server",
        execution_timeout=timedelta(minutes=30),
        extra_env: dict | None = None, 
        *args,
        **kwargs,
    ):
        env = {
            "NUM_CLIENTS": str(client_num),
        }
        # vom Aufrufer mitgebrachte ENV-Werte übernehmen/überschreiben
        if extra_env:
            env.update(extra_env)

        super().__init__(
            dag=dag,
            name=name,
            image=f"{DEFAULT_REGISTRY}/flower-server:{KAAPANA_BUILD_VERSION}",
            image_pull_secrets=["registry-secret"],
            env_vars=env,
            execution_timeout=execution_timeout,
            labels={"app": "flower-server"},
            *args,
            **kwargs,
        )
