"""Build a self-contained notebook from the versioned analysis."""
from pathlib import Path
import json

import nbformat as nb
from nbclient import NotebookClient


def build():
    text = json.loads(Path("narrative.json").read_text())
    cells = []

    def add(body, code=False):
        make = nb.v4.new_code_cell if code else nb.v4.new_markdown_cell
        cells.append(make(body.strip(), id=f"section-{len(cells):02d}"))

    add(f"# {text['title']}\n\n{text['intro']}")
    add("### 1. Verify input files\n\nAttach the linked dataset using **Add Input** on Kaggle. Locally, run **python inputs.py** in the repository first. The notebook checks file digests and works offline with the attached files.")
    checks = Path("inputs.py").read_text().split("def prepare_local")[0]
    checks = checks[checks.index("from hashlib"):].replace("from zipfile import ZipFile\nimport subprocess\n", "")
    add(checks + 'source = data_folder()\noutput = Path("results")\nprint(DATASET, VERSION, "verified")', True)
    code = Path("study.py").read_text()
    offsets = [code.index(p) for p, _ in text["chapters"]] + [len(code)]
    for (_, explanation), lo, hi in zip(text["chapters"], offsets, offsets[1:]):
        add(explanation)
        add(code[lo:hi], True)
    add("### 5. Read the estimates\n\nThe tables below show aggregate estimates. Each primary contrast includes a 95% interval.")
    add("tables = run(source, output)\n" + text["tables"], True)
    add(text["extra"])
    plot = Path("report.py").read_text().replace("from study import contrast\n", "")
    add(plot, True)
    add(text["extraCode"] + '\nfig.savefig(output / "comparison.png", dpi=160)\nplt.show()', True)
    add(text["end"])
    doc = nb.v4.new_notebook(cells=cells, metadata={"kernelspec": {
        "name": "python3", "display_name": "Python 3", "language": "python"
    }})
    NotebookClient(doc, timeout=240, kernel_name="python3", record_timing=False).execute()
    for cell in doc.cells:
        if cell.cell_type == "code":
            assert cell.execution_count is not None
            assert all(out.output_type != "error" for out in cell.outputs)
    assert any("image/png" in out.get("data", {}) for c in doc.cells for out in c.get("outputs", []))
    nb.validate(doc)
    nb.write(doc, "research.ipynb")


if __name__ == "__main__":
    build()
