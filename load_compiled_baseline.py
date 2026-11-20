"""Load unchanged computation from dtaianomaly without unrelated package imports.

Only base-class validation scaffolding is replaced; call _compute directly.
All metric class/function AST nodes are copied unchanged from pinned source.
"""
import ast,importlib.util,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent

def load():
    original=ROOT/'vendor/dtaianomaly_vus.py';target=ROOT/'vendor/dtaianomaly_compute_only.py'
    tree=ast.parse(original.read_text());keep=[]
    for node in tree.body:
        if isinstance(node,ast.ClassDef) and node.name.startswith('RangeArea'):continue
        if isinstance(node,(ast.ClassDef,ast.FunctionDef,ast.Assign,ast.AnnAssign)):keep.append(node)
    header='from abc import ABC\nimport numpy as np\nimport numba as nb\nclass ProbaMetric: pass\ndef IntegerAttribute(**kwargs): return None\ndef NoneAttribute(*args, **kwargs): return None\n'
    source=header+ast.unparse(ast.Module(body=keep,type_ignores=[]))+'\n'
    if not target.exists() or target.read_text()!=source:target.write_text(source)
    spec=importlib.util.spec_from_file_location('dtaianomaly_compute_only',target)
    module=importlib.util.module_from_spec(spec);sys.modules[spec.name]=module;spec.loader.exec_module(module)
    return module
