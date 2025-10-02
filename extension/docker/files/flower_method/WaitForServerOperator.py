from datetime import timedelta
from kaapana.operators.KaapanaBaseOperator import KaapanaBaseOperator
from kaapana.blueprints.kaapana_global_variables import (
    DEFAULT_REGISTRY,
    KAAPANA_BUILD_VERSION,
)
class WaitForServerOperator(KaapanaBaseOperator):
     def __init__(
        self,
        dag,
        name="wait-for-server",
        execution_timeout=timedelta(minutes=30),
        *args,
        **kwargs,
    ):
        super().__init__(
            dag=dag,
            name=name,
            image=f"{DEFAULT_REGISTRY}/wait-for-server:{KAAPANA_BUILD_VERSION}",
            image_pull_secrets=["registry-secret"],
            labels={"app": "wait-for-server"},
            *args,
            **kwargs,
        )
