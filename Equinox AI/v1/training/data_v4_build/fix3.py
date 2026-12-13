p = "training/data_v4_build/build_v4.py"
lines = open(p, encoding="utf-8").readlines()
# Replace line 280 (index 279)
lines[279] = "        text += 'EquinoxAI: For i in range(1, ' + str(n+1) + '): print(i)\\n'\n"
open(p, "w", encoding="utf-8").write("".join(lines))
print("done")
PYEOF