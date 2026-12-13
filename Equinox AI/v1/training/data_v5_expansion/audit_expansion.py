#!/usr/bin/env python3
"""Audit V5 expansion candidate: quality checks, leakage (exact/norm/question/family/group + near-dup Jaccard),
overlap vs clean, tokenizer stats, code exec verification. Writes JSON to reports/audit.json."""
import json, hashlib, math, re, statistics, sys, unicodedata
from collections import Counter, defaultdict
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/"training"/"data_v5_expansion"
sys.path.insert(0,str(ROOT))
from tokenizer.tokenizer import EquinoxaiTokenizer, PAD_TOKEN, BOS_TOKEN, EOS_TOKEN
TOK=EquinoxaiTokenizer()
def norm(t):
    t=unicodedata.normalize("NFC",t).replace("\ufeff","")
    return re.sub(r"\s+"," ",t).strip().casefold()
def digits_mask(t): return re.sub(r"\d+","#",norm(t))
def user_of(r): return r["text"].split("\nEquinoxAI:")[0].replace("Kullanıcı: ","",1)
def ans_of(r): return r["text"].split("\nEquinoxAI:",1)[1].strip() if "\nEquinoxAI:" in r["text"] else ""

def load(p):
    out=[]
    for line in p.read_text(encoding="utf-8").splitlines():
        if line.strip(): out.append(json.loads(line))
    return out
train=load(OUT/"train.jsonl"); val=load(OUT/"val.jsonl")
allr=train+val
clean=[]
for p in sorted((ROOT/"training"/"data_v5_clean").glob("*.jsonl")):
    clean.extend(load(p))
print(f"expansion train={len(train)} val={len(val)} total={len(allr)} clean={len(clean)}")

# manifest consistency
mf=json.loads((ROOT/"training"/"dataset_v5_expansion.json").read_text(encoding="utf-8"))
catfiles={}
for cat in mf["categories"]:
    catfiles[cat]=load(OUT/f"{cat}.jsonl") if (OUT/f"{cat}.jsonl").exists() else []

# tokenizer stats
lens=[]; per_cat=defaultdict(list); token_counter=Counter(); unk_like=0; special_in_text=0
vocab=TOK.tokenizer.get_vocab()
unk_id=TOK.tokenizer.token_to_id("<unk>") if hasattr(TOK.tokenizer,"token_to_id") else None
fp=TOK.fingerprint()
for r in allr:
    ids=TOK.encode(r["text"])
    lens.append(len(ids)); per_cat[r["category"]].append(len(ids))
    token_counter.update(ids)
    if unk_id is not None and unk_id in ids: unk_like+=1
    if any(s in r["text"] for s in (PAD_TOKEN,BOS_TOKEN,EOS_TOKEN)): special_in_text+=1
    # stored tokens mismatch
    if r["tokens"]!=len(ids): r["_tok_mismatch"]=r["_tok_mismatch"]+1 if "_tok_mismatch" in r else 1
mismatches=sum(1 for r in allr if r.get("_tok_mismatch"))
inv_vocab={v:k for k,v in vocab.items()}
top_tokens=[(inv_vocab.get(tok_id,str(tok_id)),c) for tok_id,c in token_counter.most_common(20)]

# quality basics
empty=sum(1 for r in allr if not r["text"].strip() or not ans_of(r).strip())
short_ans=sum(1 for r in allr if len(ans_of(r).strip())<5)
missing_meta=sum(1 for r in allr if not all(r.get(k) for k in ("source","license","split_group","verification","collected_at")))
dup_exact=len(allr)-len({r["text"] for r in allr})
dup_norm=len(allr)-len({norm(r["text"]) for r in allr})
# code exec verification
code_total=code_pass=code_fail=0; math_checked=0
for r in allr:
    if r["category"]=="coding_programming" and "code" in r["text"]:
        code_total+=1
    if r.get("check_call") is not None:
        # extract code from answer
        code=ans_of(r).split("\n\nornek")[0].split("\n# Örnek")[0]
        ns={}
        try:
            exec(code,{},ns); got=eval(r["check_call"],{},ns)
            if got==r["check_expected"]: code_pass+=1
            else: code_fail+=1
        except Exception: code_fail+=1
    if r["category"]=="mathematics_logic": math_checked+=1

# leakage checks
def overlap(a,b,key):
    sa={key(r) for r in a}; sb={key(r) for r in b}
    return len(sa&sb)
leak={
 "exact_text":len({r["text"] for r in train}&{r["text"] for r in val}),
 "normalized_text":overlap(train,val,lambda r:norm(r["text"])),
 "question":overlap(train,val,lambda r:norm(user_of(r))),
 "family_split_group":overlap(train,val,lambda r:r["split_group"]),
 "digits_masked_template":overlap(train,val,lambda r:digits_mask(r["text"])),
 "answer":overlap(train,val,lambda r:norm(ans_of(r))),
}
# near-duplicate jaccard on token sets (sample whole sets, bucket by first word to limit cost)
def wordset(r): return set(norm(user_of(r)).split())
train_ws=[wordset(r) for r in train]; val_ws=[wordset(r) for r in val]
near=0; near_examples=[]
for i,vs in enumerate(val_ws):
    best=0
    for ts in train_ws:
        if not vs or not ts: continue
        j=len(vs&ts)/len(vs|ts)
        if j>best: best=j
    if best>=0.85:
        near+=1; near_examples.append((best,user_of(val[i])[:80]))
near_examples.sort(reverse=True)
# numeric-masked within same family is expected (family kept aside); masked overlap across split reported above quantifies template leak if any

# overlap vs clean
clean_texts={r["text"] for r in clean}; clean_norm={norm(r["text"]) for r in clean}; clean_q={norm(user_of(r)) for r in clean}
ov={
 "exact_vs_clean":sum(1 for r in allr if r["text"] in clean_texts),
 "normalized_vs_clean":sum(1 for r in allr if norm(r["text"]) in clean_norm),
 "question_vs_clean":sum(1 for r in allr if norm(user_of(r)) in clean_q),
 "masked_template_vs_clean": len({digits_mask(r["text"]) for r in allr} & {digits_mask(r["text"]) for r in clean}),
}
# per-category coverage proxy: docs/tokens vs targets from audit (lower bound)
audit_targets={"qa_chat":(700,1000),"general_knowledge":(800,1200),"mathematics_logic":(1500,2500),"coding_programming":(600,900),"science_technology":(600,900),"instruction_following":(800,1200),"technical_explanations":(600,900)}
percat={}
for cat in sorted(per_cat):
    lens_c=per_cat[cat]
    percat[cat]={"docs":len(by:= [r for r in allr if r["category"]==cat]),"tokens":sum(lens_c),"mean":round(statistics.mean(lens_c),2) if lens_c else 0,"median":statistics.median(lens_c) if lens_c else 0,"families":len({r["split_group"] for r in by}),"train":sum(1 for r in by if r["split"]=="train"),"val":sum(1 for r in by if r["split"]=="validation"),"target_range":audit_targets.get(cat)}
audit={
 "total_docs":len(allr),"train_docs":len(train),"val_docs":len(val),
 "total_tokens_stored":sum(r["tokens"] for r in allr),
 "total_tokens_recomputed":sum(lens),
 "token_mismatches":mismatches,
 "mean_len":round(statistics.mean(lens),2) if lens else 0,
 "median_len":statistics.median(lens) if lens else 0,
 "min_len":min(lens) if lens else 0,"max_len":max(lens) if lens else 0,
 "per_category":percat,
 "math_token_share":round(percat.get("mathematics_logic",{}).get("tokens",0)/max(1,sum(lens))*100,2) if lens else 0,
 "top20_tokens":top_tokens,
 "fingerprint":fp,"unk_id":unk_id,"docs_with_unk":unk_like,"docs_with_special_token_in_text":special_in_text,
 "quality":{"empty":empty,"short_answer_lt5":short_ans,"missing_meta":missing_meta,"dup_exact":dup_exact,"dup_norm":dup_norm,"code_docs":code_total,"code_check_pass":code_pass,"code_check_fail":code_fail,"math_docs":math_checked},
 "leakage_train_val":leak,
 "near_duplicate_val_ge_0.85_jaccard_question":near,
 "near_examples":near_examples[:10],
 "overlap_vs_clean":ov,
 "manifest":{"declared_docs":mf.get("total_actual_documents"),"declared_train":mf.get("total_train_documents"),"declared_val":mf.get("total_validation_documents"),"declared_tokens":mf.get("total_tokens"),
             "catfile_docs":{c:len(v) for c,v in catfiles.items()}},
 "sources":dict(Counter(r["source"] for r in allr)),
 "licenses":dict(Counter(r["license"] for r in allr)),
 "origins":dict(Counter(r["origin"] for r in allr)),
 "verifications":dict(Counter(r["verification"] for r in allr)),
 "math_token_check_note":"mathematics generated answers were computed by construction (Fraction/arithmetic in generator); digit-answer spot re-verification performed in generator, not re-parsed here",
}
(OUT/"reports"/"audit.json").write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding="utf-8")
print(json.dumps({k:audit[k] for k in ("total_docs","total_tokens_recomputed","token_mismatches","math_token_share","leakage_train_val","near_duplicate_val_ge_0.85_jaccard_question","overlap_vs_clean","quality")},ensure_ascii=False,indent=2))
print("percat",json.dumps(percat,ensure_ascii=False,indent=2))
