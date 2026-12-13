p = "training/data_v4_build/run_build.py"
lines = open(p, encoding="utf-8").readlines()
# Remove mangled line 2
del lines[1]
# Add sys.path at top using forward slashes
lines.insert(1, "import sys\nsys.path.insert(0, 'C:/Users/musab/OneDrive/Belgeler/VisualStudioCode/EquinoxAI/Equinox AI/v1')\n")
open(p, "w", encoding="utf-8").write("".join(lines))
print("done")
PYEOF