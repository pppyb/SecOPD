import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_release_audit_passes():
    subprocess.run(["python", "scripts/audit_release.py"], cwd=ROOT, check=True)


def test_shell_scripts_parse():
    scripts = sorted(ROOT.glob("**/*.sh"))
    assert scripts
    for script in scripts:
        subprocess.run(["bash", "-n", str(script)], check=True)
