"""F1 race result prediction: data, features, training, evaluation, monitoring and serving."""
__version__ = "1.0.0"

import os as _os

_os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
_os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
