"""Create a throwaway project, then use the public CLI. No model, API or adapter."""
from pathlib import Path
import shutil
import subprocess
import sys

ENCODER = """import json
import sys
from pathlib import Path

options = json.loads(Path("encoder.json").read_text())
document = json.load(sys.stdin)
if options.get("discard"):
    document.pop("readings")
separators = (",", ":") if options.get("compact") else None
print(json.dumps(document, ensure_ascii=options["ascii"], indent=options.get("indent"), separators=separators))
"""


def create(root: Path):
    root.mkdir(parents=True, exist_ok=False)
    for name in ("job.yaml", "gate.py"):
        shutil.copyfile(Path(__file__).with_name(name), root / name)
    project = root / "project"
    project.mkdir()
    (project / "encode.py").write_text(ENCODER, encoding="utf-8")
    (project / "encoder.json").write_text('{"ascii":true,"indent":2}\n', encoding="utf-8")
    subprocess.run(["git", "init", "-q"], cwd=project, check=True)
    subprocess.run(["git", "add", "encode.py", "encoder.json"], cwd=project, check=True)
    subprocess.run(["git", "-c", "user.name=Demo", "-c", "user.email=demo@localhost",
                    "-c", "core.hooksPath=/dev/null", "-c", "commit.gpgsign=false",
                    "commit", "-qm", "Original encoding"], cwd=project, check=True)
    return root / "job.yaml"


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Pass the path of a new directory outside the source tree.")
    job = create(Path(sys.argv[1]).resolve())
    subprocess.run([sys.executable, "-m", "posttrain_rsi", "up", str(job)], check=True)
