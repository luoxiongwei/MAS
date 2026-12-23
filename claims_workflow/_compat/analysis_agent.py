# Compatibility import for the former flat module path.
import sys
from importlib import import_module

_module = import_module("claims_workflow.agent.analysis_agent")
sys.modules[__name__] = _module
