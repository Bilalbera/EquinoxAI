#!/usr/bin/env python3
import json, hashlib, re, sys
from collections import defaultdict
from pathlib import Path
import unicodedata
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/"training"/"data_v5_expansion"
SEED=20261209; COLLECTED="2026-12-09"
sys.path.insert(0,str(ROOT))
from tokenizer.tokenizer import EquinoxaiTokenizer
TOK=EquinoxaiTokenizer()
def norm(t):
    t=unicodedata.normalize("NFC",t).replace("\ufeff","")
    return re.sub(r"\s+"," ",t).strip().casefold()
def user_of(r): return r["text"].split("\nEquinoxAI:")[0].replace("Kullanıcı: ","",1)
def ans_of(r): return r["text"].split("\nEquinoxAI:",1)[1].strip() if "\nEquinoxAI:" in r["text"] else ""
def load(p):
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
allr=load(OUT/"train.jsonl")+load(OUT/"val.jsonl")
clean=[]
for p in sorted((ROOT/"training"/"data_v5_clean").glob("*.jsonl")): clean.extend(load(p))
clean_norm={norm(r["text"]) for r in clean}; clean_q={norm(user_of(r)) for r in clean}
kept=[]; dropped=[]
for r in allr:
    if norm(r["text"]) in clean_norm or norm(user_of(r)) in clean_q:
        dropped.append(r)
    else: kept.append(r)
print(f"dropped_clean_overlap={len(dropped)} kept={len(kept)}")
for r in dropped[:20]: print("DROP", r["category"], user_of(r)[:90])
# also drop duplicate normalized answers across splits: keep first occurrence only (same answer, different question is train/val leak risk)
seen_ans={}; final=[]; dropped_ans=0
for r in kept:
    a=norm(ans_of(r))
    if a in seen_ans and seen_ans[a]!=r["split_group"]:
        dropped_ans+=1; continue
    seen_ans.setdefault(a,r["split_group"]); final.append(r)
print(f"dropped_answer_collision={dropped_ans} final={len(final)}")
for r in final: r["tokens"]=len(TOK.encode(r["text"]))
by_cat=defaultdict(list)
for r in final: by_cat[r["category"]].append(r)
fam_split={}
for cat,recs in by_cat.items():
    fams=defaultdict(list)
    for r in recs: fams[r["split_group"]].append(r)
    target=len(recs)*0.10
    ordered=sorted(fams.items(), key=lambda kv: hashlib.sha256((str(SEED)+kv[0]).encode()).hexdigest())
    val=0; assign={}
    for fam,fr in ordered:
        if val < target and val+len(fr) <= max(target*1.35,target+15):
            assign[fam]="validation"; val+=len(fr)
        else: assign[fam]="train"
    if val==0 and len(recs)>30:
        sm=min(fams.items(), key=lambda kv: len(kv[1])); assign[sm[0]]="validation"
    fam_split.update(assign)
for r in final: r["split"]=fam_split[r["split_group"]]
final.sort(key=lambda r:(r["category"],r["split_group"],r["id"]))
cat_order=["qa_chat","general_knowledge","mathematics_logic","coding_programming","science_technology","instruction_following","english_translation","technical_explanations"]
by_cat=defaultdict(list)
for r in final: by_cat[r["category"]].append(r)
for cat in cat_order:
    with (OUT/f"{cat}.jsonl").open("w",encoding="utf-8") as f:
        for rr in by_cat.get(cat,[]): f.write(json.dumps(rr,ensure_ascii=False)+"\n")
tr=sorted([r for r in final if r["split"]=="train"],key=lambda r:(r["category"],r["id"]))
va=sorted([r for r in final if r["split"]=="validation"],key=lambda r:(r["category"],r["id"]))
for name,recs in [("train.jsonl",tr),("val.jsonl",va)]:
    with (OUT/name).open("w",encoding="utf-8") as f:
        for rr in recs: f.write(json.dumps(rr,ensure_ascii=False)+"\n")
tt=sum(r["tokens"] for r in final)
mf={"schema_version":2,"dataset_version":"5.0-expansion-candidate","description":"EquinoxAI V5 expansion candidate dataset (separate from data_v5_clean; not yet merged; no training started)","total_target_documents":len(final),"seed":SEED,"collected_at":COLLECTED,"categories":{},"total_actual_documents":len(final),"total_train_documents":len(tr),"total_validation_documents":len(va),"total_tokens":tt}
for cat in cat_order:
    mf["categories"][cat]={"documents":[{"path":f"data_v5_expansion/{cat}.jsonl","title":f"V5 expansion {cat}","document_count":len(by_cat.get(cat,[])),"source":"EquinoxAI V5 expansion (proje içi özgün içerik)","license":"project-authored","source_type":"authored+generated_expansion"}],"files":[]}
(ROOT/"training"/"dataset_v5_expansion.json").write_text(json.dumps(mf,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
print(f"FINAL docs={len(final)} tokens={tt} train={len(tr)} val={len(va)} overlap={len({r['split_group'] for r in tr}&{r['split_group'] for r in va})}")
for cat in cat_order:
    rr=by_cat.get(cat,[]); print(cat,len(rr),sum(x["tokens"] for x in rr),sum(1 for x in rr if x["split"]=="train"),sum(1 for x in rr if x["split"]=="validation"))
