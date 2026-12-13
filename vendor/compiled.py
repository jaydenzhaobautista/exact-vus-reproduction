"""Load the pinned dtaianomaly computation without its validation framework."""

import ast
import os
import sys
from functools import lru_cache
from types import ModuleType

from . import checked_source


def _validation_stub(**kwargs):
    # The benchmark calls _compute directly, bypassing attribute validators.
    return None


@lru_cache(maxsize=1)
def load():
    """Compile the original VUS methods in memory, preserving source locations."""
    source = checked_source("dtaianomaly_vus.py")
    os.environ.setdefault("NUMBA_CACHE_DIR", str(source.parents[1] / "output/numba"))
    tree = ast.parse(source.read_text(), filename=str(source))
    # The unrelated RangeArea classes require the full validation package.
    # Leave every numerical function, decorator and VUS method unchanged.
    tree.body = [
        node
        for node in tree.body
        if not (
            isinstance(node, ast.ImportFrom)
            and node.module.startswith("dtaianomaly.")
            or isinstance(node, ast.ClassDef)
            and node.name.startswith("RangeArea")
        )
    ]
    module = ModuleType("vendor._compiled_vus")
    module.__file__ = str(source)
    module.ProbaMetric = type("ProbaMetric", (), {})
    module.IntegerAttribute = _validation_stub
    sys.modules[module.__name__] = module
    try:
        exec(compile(tree, str(source), "exec"), vars(module))
    except Exception:
        del sys.modules[module.__name__]
        raise
    return module
