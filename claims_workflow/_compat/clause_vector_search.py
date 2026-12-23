# Compatibility import for the former flat module path.
import sys
from importlib import import_module

_module = import_module("claims_workflow.tools.clause_vector_search")
sys.modules[__name__] = _module
