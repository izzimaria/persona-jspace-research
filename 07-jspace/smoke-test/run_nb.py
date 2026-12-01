import json, sys
nb = json.load(open(sys.argv[1]))
src = "\n\n".join(c["source"] for c in nb["cells"] if c["cell_type"] == "code" and not c["source"].startswith("!pip"))
src = src.replace("plt.show()", "plt.close()")
src = "import matplotlib; matplotlib.use('Agg')\n" + src.replace("\nPATHS\n", "\nprint(PATHS)\n")
open("nb_code.py", "w").write(src)
