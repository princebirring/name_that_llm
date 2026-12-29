"""Pull the module sources the G0 fork notebook writes (`Path("x.py").write_text(r'''...''')`)."""
import json
import re
from pathlib import Path

FORK = Path(__file__).resolve().parent.parent / "kaggle_fork" / "ntl_fork_who_wrote_it.ipynb"
_PAT = re.compile(r"""Path\("([\w.]+)"\)\.write_text\(r'''(.*?)''', encoding="utf-8"\)""", re.S)


def load_cells(path=FORK):
    return json.loads(Path(path).read_text())["cells"]


def cell_source(cell):
    return "".join(cell["source"])


def module_cells(cells):
    """name -> (cell index, source) for every raw-string module write."""
    out = {}
    for i, c in enumerate(cells):
        if c["cell_type"] != "code":
            continue
        for m in _PAT.finditer(cell_source(c)):
            out[m.group(1)] = (i, m.group(2))
    return out


def module_source(name, path=FORK):
    return module_cells(load_cells(path))[name][1]
