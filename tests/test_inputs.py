import hashlib
from zipfile import ZipFile

import pytest
import inputs


def test_allowlist_and_reject_drift(tmp_path, monkeypatch):
    content = b"sample only"
    monkeypatch.setattr(inputs, "INPUTS", {"kept.csv": hashlib.sha256(content).hexdigest()})
    with ZipFile(tmp_path / "raw.zip", "w") as archive:
        archive.writestr("kept.csv", content)
        archive.writestr("ignored.csv", b"skip")
    assert inputs.prepare_local(tmp_path) == tmp_path
    assert not (tmp_path / "ignored.csv").exists()
    (tmp_path / "kept.csv").write_bytes(b"wrong version")
    with pytest.raises(ValueError, match="Unexpected data version"):
        inputs.prepare_local(tmp_path)
