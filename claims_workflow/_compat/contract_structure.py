# Compatibility import for the former flat module path.
import sys
from importlib import import_module

_module = import_module("claims_workflow.tools.contract_structure")
sys.modules[__name__] = _module
