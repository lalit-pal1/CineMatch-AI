"""
Executes `notebooks/cinematch_analysis.ipynb` with the cinematch-env kernel inside the sandbox environment.
"""

import os
import sys
from pathlib import Path

# Configure environment variables to stay inside project sandbox
project_root = Path("C:/Users/Lalit/.gemini/antigravity/scratch/cinematch")
os.environ["IPYTHONDIR"] = str(project_root / ".ipython")
os.environ["JUPYTER_CONFIG_DIR"] = str(project_root / ".jupyter")
os.environ["JUPYTER_DATA_DIR"] = str(project_root / ".local" / "share" / "jupyter")
os.environ["JUPYTER_RUNTIME_DIR"] = str(project_root / ".local" / "share" / "jupyter" / "runtime")

# Create directories if they don't exist
for env_dir in ["IPYTHONDIR", "JUPYTER_CONFIG_DIR", "JUPYTER_DATA_DIR", "JUPYTER_RUNTIME_DIR"]:
    Path(os.environ[env_dir]).mkdir(parents=True, exist_ok=True)

# Rebuild clean notebook first
from build_notebook import create_cinematch_notebook
create_cinematch_notebook()

import nbformat
from nbconvert.preprocessors import ExecutePreprocessor

def main():
    nb_path = project_root / "notebooks" / "cinematch_analysis.ipynb"
    print(f"Loading notebook: {nb_path}")
    
    with open(nb_path, "r", encoding="utf-8") as f:
        nb = nbformat.read(f, as_version=4)

    ep = ExecutePreprocessor(timeout=300, kernel_name="cinematch-env")
    
    print("Executing all notebook cells...")
    ep.preprocess(nb, {"metadata": {"path": str(project_root / "notebooks")}})
    print("All cells executed successfully!")

    with open(nb_path, "w", encoding="utf-8") as f:
        nbformat.write(nb, f)
    print(f"Successfully saved executed notebook to: {nb_path}")

    # Verify report images
    report_dir = project_root / "report"
    print("\nGenerated Report Artifacts:")
    for f in report_dir.glob("*.png"):
        size_kb = f.stat().st_size / 1024
        print(f"  - {f.name}: {size_kb:.1f} KB")

if __name__ == "__main__":
    main()
