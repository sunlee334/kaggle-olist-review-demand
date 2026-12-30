"""Build and execute the same study on a local machine or on Kaggle."""
import json
from pathlib import Path

import nbformat as nb
from nbclient import NotebookClient


def build():
    text = json.loads(Path("narrative.json").read_text())
    cells = []

    def add(body, *, code=False, fold=False):
        make = nb.v4.new_code_cell if code else nb.v4.new_markdown_cell
        cell = make(body.strip(), id=f"section-{len(cells):02d}")
        if fold:
            cell.metadata["jupyter"] = {"source_hidden": True}
        cells.append(cell)

    add(f"# {text['title']}\n\n{text['intro']}")
    add("## 1. Verify the data\n\nAttach the linked dataset with **Add Input** on Kaggle. "
        "For a local run, use `python inputs.py` in the repository first. "
        "The notebook checks every required file against its recorded checksum and runs offline.")
    checks = Path("inputs.py").read_text().split("def prepare_local")[0]
    checks = checks[checks.index("from hashlib"):].replace("from zipfile import ZipFile\nimport subprocess\n", "")
    add(checks + 'source = data_folder()\noutput = Path("results")\nprint(DATASET, VERSION, "verified")',
        code=True, fold=True)

    code = Path("study.py").read_text()
    offsets = [code.index(p) for p, _ in text["chapters"]] + [len(code)]
    for (_, explanation), lo, hi in zip(text["chapters"], offsets, offsets[1:]):
        add(explanation)
        add(code[lo:hi], code=True, fold=True)

    plots = Path("report.py").read_text().replace("from study import contrast\n", "")
    add(text["evaluation"])
    add(plots, code=True, fold=True)
    add(text["primary"], code=True)
    for explanation, commands in text["results"]:
        add(explanation)
        add(commands, code=True)
    add(text["end"])

    doc = nb.v4.new_notebook(cells=cells, metadata={"kernelspec": {
        "name": "python3", "display_name": "Python 3", "language": "python"
    }})
    NotebookClient(doc, timeout=240, kernel_name="python3", record_timing=False).execute()
    outputs = []
    for cell in doc.cells:
        if cell.cell_type == "code":
            assert cell.execution_count is not None
            outputs.extend(cell.outputs)
    assert all(out.output_type != "error" for out in outputs)
    assert sum("image/png" in out.get("data", {}) for out in outputs) == 3
    nb.validate(doc)
    nb.write(doc, "research.ipynb")


if __name__ == "__main__":
    build()
