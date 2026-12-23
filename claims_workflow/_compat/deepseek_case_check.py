# Compatibility import for the former flat module path.
import sys
from importlib import import_module

_module = import_module("claims_workflow.workflow.deepseek_case_check")
if __name__ == "__main__":
    _module.main()
else:
    sys.modules[__name__] = _module
