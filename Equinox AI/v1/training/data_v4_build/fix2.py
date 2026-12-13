p = "training/data_v4_build/build_v4.py"
lines = open(p, encoding="utf-8").readlines()
# Line 280 is index 279
new_line = '        text += "EquinoxAI: For i in range(1, " + str(n+1) + "): print(i)\\n"\n'
lines[279] = new_line
open(p, "w", encoding="utf-8").write("".join(lines))
print("done")
print(repr(lines[279]))
PYEOF