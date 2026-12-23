# Compatibility import for the former flat module path.
import sys
from importlib import import_module

_module = import_module("claims_workflow.workflow.intake_web")
sys.modules[__name__] = _module
