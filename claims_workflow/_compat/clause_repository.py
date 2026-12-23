# Compatibility import for the former flat module path.
import sys
from importlib import import_module

_module = import_module("claims_workflow.tools.clause_repository")
sys.modules[__name__] = _module
