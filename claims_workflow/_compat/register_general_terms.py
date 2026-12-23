# Compatibility import for the former flat module path.
import sys
from importlib import import_module

_module = import_module("claims_workflow.tools.register_general_terms")
if __name__ == "__main__":
    _module.main()
else:
    sys.modules[__name__] = _module
