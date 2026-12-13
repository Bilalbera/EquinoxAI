p = "training/data_v4_build/build_v4.py"
lines = open(p, encoding="utf-8").readlines()
# The broken text is on lines 222, 223, 224 (1-indexed) = indices 221, 222, 223
# Replace with a single correct line
correct_line = "            text = f\"Kullanıcı: {base} TL'in %{percent}'i ne kadar?\\nEquinoxAI: {base} × {percent}/100 = {answer}. Kontrol: {base}'ın %{p10}'i {t1}, %{pmod}'i {t2}, ikisinin toplamı {t1 + t2}.\\n\"\n"
fixed = lines[:221] + [correct_line] + lines[224:]
open(p, "w", encoding="utf-8").write("".join(fixed))
print("done")
# Verify
lines2 = open(p, encoding="utf-8").readlines()
for i in range(215, 226):
    print(f"  {i+1}: {repr(lines2[i][:120])}")
PYEOF