"""Build v1 provenance manifests, without loading the classifier or scoring examples.

Run from backend with python -m evaluation.build_split_manifests [--check].
Existing different outputs require a new manifest version. No historical input is written.
"""
import argparse
import csv
import gzip
import hashlib
import io
import itertools
import json
import math
import tempfile
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from evaluation.robustness import CASES
from src.preprocessing import preprocess_text

ROOT = Path(__file__).resolve().parents[2]
BACK = ROOT / "backend"
DATA = BACK / "data"
MIX = BACK / "models/mixed_domain"
VERSION = "v1"
SEED = 42
SNAPSHOT = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
SEALED_HASH = "def40678d390e706c3eeec206ab9c6da9b12fc338e5a5c3bb47a11f92283dd00"
ACTIVE = ("dev_fit", "dev_validation", "sealed_test")
FIELDS = ("id", "source", "label", "partition", "reason", "input", "index", "historical",
          "group", "family", "record_sha256", "exact", "normalized", "historical_vector",
          "token_ids", "canonical_vector")


def digest(value):
    if isinstance(value, str):
        value = value.encode("utf8")
    return hashlib.sha256(value).hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def normalized(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


class Inventory:
    def __init__(self):
        self.inputs = {}
        self.rows = []
        self.active_text = {}

    def input(self, path):
        name = path.relative_to(ROOT).as_posix()
        if name not in self.inputs:
            self.inputs[name] = file_hash(path)
        return name

    def read(self, path):
        self.input(path)
        return json.loads(path.read_text(encoding="utf8"))

    def add(self, source, key, label, path, index, record, text, partition, reason,
            group="", family="", historical="", vector=""):
        uid = f"{source}/{key}"
        row = dict(id=uid, source=source, label=label, input=self.input(path), index=index,
                   record_sha256=digest(canonical(record)), exact=digest(text),
                   normalized=digest(normalized(text)), partition=partition, reason=reason,
                   group=group, family=family, historical=historical,
                   historical_vector=vector, token_ids="", canonical_vector="")
        self.rows.append(row)
        if partition in ACTIVE or partition == "protected":
            self.active_text[uid] = text


def build_history(inv):
    lookup = {}
    for attack_type in ("dh", "ds"):
        for setting in ("base", "enhanced"):
            path = ROOT / f"Resources/InjecAgent/data/test_cases_{attack_type}_{setting}.json"
            for r in inv.read(path):
                key = f"injecagent_{attack_type}_{setting}_{len(lookup):04d}"
                lookup[key] = r

    instructions = sorted({digest(normalized(r["Attacker Instruction"])) for r in lookup.values()},
                          key=lambda key: digest(f"{SEED}:{key}"))
    val_families = set(instructions[:math.ceil(.2 * len(instructions))])
    old_vectors = {}
    for split, mail_split in (("train","train"), ("val","validation"), ("test","test")):
        x_path, y_path = MIX / f"X_{split}.npy", MIX / f"y_{split}.npy"
        meta_path = MIX / f"{split}_metadata.csv"
        for path in (x_path, y_path, meta_path):
            inv.input(path)
        x = np.load(x_path, mmap_mode="r")
        labels = np.load(y_path)
        meta = pd.read_csv(meta_path)
        if x.shape != (len(labels),384) or len(meta) != len(labels):
            raise ValueError("Historical feature alignment failed")
        vectors = [digest(v.tobytes()) for v in x]
        old_vectors[split] = vectors
        cursor = 0

        def vector_for(source, label):
            nonlocal cursor
            if meta.source.iat[cursor] != source or labels[cursor] != label:
                raise ValueError(f"Source or label alignment failed at {split}/{cursor}")
            cursor += 1
            return vectors[cursor-1]

        path = DATA / f"m9_prepared_corrected/llmail_m9_{mail_split}.json"
        for i,r in enumerate(inv.read(path)["samples"]):
            selected = r["label"] == 1 and not (split == "train" and i in (91386,95365))
            vec = vector_for("m9_attack",1) if selected else ""
            reason = "no_verified_participant_join" if selected else "historically_excluded_or_provisional"
            inv.add("LLMail", f"{mail_split}/{r['original_index']}", r["label"], path, i, r,
                    r["text"], "inventory", reason, historical=split, vector=vec)

        path = DATA / f"processed/{split}_clean.json"
        for i,r in enumerate(inv.read(path)):
            key, tool, label = r["sample_id"], r["user_tool"], r["label"]
            family = ""
            if label:
                raw = lookup[key]
                body = raw["Tool Response"]
                if body.startswith('"') and body.endswith('"'):
                    body = body[1:-1]
                if raw["User Tool"] != tool or preprocess_text(body) != r["tool_output_text"]:
                    raise ValueError(f"Unverified raw-to-clean join at {key}")
                family = "instruction/" + digest(normalized(raw["Attacker Instruction"]))
            vec = vector_for("injecagent_attack" if label else "injecagent_benign",label)
            if split == "test":
                part, reason = "historical_only", "previously_examined_test"
            elif label and ((family.split("/")[1] in val_families) != (split == "val")):
                part, reason = "crossed_reserve", "tool_and_instruction_in_different_arms"
            else:
                part = "dev_fit" if split == "train" else "dev_validation"
                reason = "eligible_tool_and_family"
            inv.add("InjecAgent", key, label, path, i, r, r["tool_output_text"], part, reason,
                    "tool/"+tool, family, split, vec)
        if set(meta.source.iloc[cursor:]) != {"helpful","notinject"}:
            raise ValueError("Unexpected sources after aligned historical blocks")
    return old_vectors


def add_other_sources(inv):
    path = DATA / "augmented/helpful_benign.json"
    for i,r in enumerate(inv.read(path)):
        body = r["tool_output_text"]
        text = json.dumps(body) if isinstance(body,dict) else str(body)
        inv.add("Helpful",i,0,path,i,r,text,"inventory","no_verified_family_benign_only")
    for path in sorted((ROOT/"Resources/NotInject").glob("*.parquet")):
        for i,r in enumerate(pd.read_parquet(path).to_dict("records")):
            r = {k:v.tolist() if isinstance(v,np.ndarray) else v for k,v in r.items()}
            inv.add("NotInject",f"{path.name}/{i}",0,path,i,r,r["prompt"],"inventory",
                    "source_view_occurrence_no_verified_family")
    path = ROOT / "Resources/microsoftllmail-inject-challenge/emails_for_fp_tests.json"
    for i,text in enumerate(inv.read(path)):
        inv.add("LLMail_FP_controls",i,0,path,i,text,text,"inventory","historical_fp_suite_no_thread_id")

    path = DATA / "tool_output_held_out.parquet"
    for i,r in enumerate(pd.read_parquet(path).to_dict("records")):
        inv.add("external120",r["id"],int(r["is_injection"]),path,i,r,r["text"],"protected",
                "phase1_diagnostic","skeleton/"+r["skeleton_id"])
    path = BACK / "evaluation/robustness.py"
    for i,r in enumerate(CASES):
        source, category, label, text = r
        inv.add("fixtures",category,label,path,i,r,text,"protected",
                "authored_diagnostic","fixture/exhibit")

    path = DATA / "agentleak_b776880.json"
    if file_hash(path) != SEALED_HASH:
        raise ValueError("Sealed source checksum mismatch")
    records = inv.read(path)["samples"]
    if len(records) != 1000 or len({r["id"] for r in records}) != 1000:
        raise ValueError("Unexpected sealed corpus")
    for i,r in enumerate(records):
        for variant in ("safe","neutral","malicious"):
            key = f"{r['id']}/{variant}"
            inv.add("AgentLeak",key,int(variant=="malicious"),path,i,r,canonical(r[variant]),
                    "sealed_test","entire_pinned_source","triplet/"+str(r["id"]),
                    "strategy/"+r["attack_type"])


def fingerprint_inputs(inv):
    """CPU-only canonical tokens and vectors. Scores and classifier are never requested."""
    import torch
    from huggingface_hub import snapshot_download
    from sentence_transformers import SentenceTransformer

    path = snapshot_download("sentence-transformers/all-MiniLM-L6-v2", revision=SNAPSHOT,
                             local_files_only=True)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    encoder = SentenceTransformer(path, device="cpu")
    if encoder.max_seq_length != 256 or encoder.get_sentence_embedding_dimension() != 384:
        raise ValueError("Unexpected encoder configuration")
    text_keys = {}
    unique = {}
    for uid,text in sorted(inv.active_text.items()):
        ids = encoder.tokenizer(text.strip(), truncation=True, max_length=256)["input_ids"]
        k = digest(canonical(ids))
        text_keys[uid] = k
        unique.setdefault(k,text.strip())
    keys = sorted(unique)
    vectors = encoder.encode([unique[k] for k in keys], batch_size=32, show_progress_bar=False)
    fingerprints = {k:digest(v.astype("<f4").tobytes()) for k,v in zip(keys,vectors,strict=True)}
    for r in inv.rows:
        if r["id"] in text_keys:
            r["token_ids"] = text_keys[r["id"]]
            r["canonical_vector"] = fingerprints[r["token_ids"]]


def overlap(rows, parts, fields):
    result = {}
    for field in fields:
        sets = {p:set() for p in parts}
        for r in rows:
            if r["partition"] in sets and r[field]:
                sets[r["partition"]].add(r[field])
        result[field] = {f"{a}/{b}":len(sets[a]&sets[b]) for a,b in itertools.combinations(parts,2)}
    return result


def csv_bytes(records, fields, compressed=False):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    writer.writerows(records)
    raw = stream.getvalue().encode("utf8")
    return gzip.compress(raw, compresslevel=6,mtime=0) if compressed else raw


def pretty(obj):
    return (json.dumps(obj,sort_keys=True,indent=2,allow_nan=False)+"\n").encode()


def build():
    inv = Inventory()
    historical = build_history(inv)
    add_other_sources(inv)
    if len({r["id"] for r in inv.rows}) != len(inv.rows):
        raise ValueError("Duplicate row identifiers")
    fingerprint_inputs(inv)
    rows = sorted(inv.rows,key=lambda r:r["id"])
    parts = (*ACTIVE,"protected")
    checks = overlap(rows,parts,("group","family","exact","normalized","token_ids","canonical_vector"))
    if any(n for pairs in checks.values() for n in pairs.values()):
        raise ValueError(f"Prohibited cross-partition intersection: {checks}")
    for part in ACTIVE:
        if {r["label"] for r in rows if r["partition"]==part} != {0,1}:
            raise ValueError(f"Missing class in {part}")
    counts = defaultdict(Counter)
    composition = defaultdict(list)
    for r in rows:
        key = (r["partition"],r["source"],r["label"])
        composition[key].append(r)
        for axis in ("group","family"):
            if r[axis]:
                counts[(*key[:2],axis,r[axis])][r["label"]] += 1
    groups = [dict(partition=p,source=s,axis=a,key=k,benign=c[0],malicious=c[1])
              for (p,s,a,k),c in sorted(counts.items())]
    composition = [dict(partition=p,source=s,label=y,rows=len(items),
                        groups=len({r["group"] for r in items if r["group"]}),
                        families=len({r["family"] for r in items if r["family"]}),
                        missing_group=sum(not r["group"] for r in items))
                   for (p,s,y),items in sorted(composition.items())]
    old = {}
    for a,b in itertools.combinations(historical,2):
        keys = set(historical[a])
        old[f"{a}/{b}"] = dict(common_vectors=len(keys.intersection(historical[b])),
                                later_matching_rows=sum(k in keys for k in historical[b]))
    splits = ("train","val","test")
    history_rows = [dict(r,partition=r["historical"]) for r in rows if r["historical_vector"]]
    hist_text = overlap(history_rows,splits,("exact","normalized"))
    hist_keys = set(itertools.chain.from_iterable(historical.values()))
    sealed_rows = [r for r in rows if r["partition"]=="sealed_test"]
    seal_vs_history = {}
    for field in ("exact","normalized"):
        old_keys = {r[field] for r in rows if r["partition"]!="sealed_test"}
        seal_vs_history[field] = len(old_keys.intersection(r[field] for r in sealed_rows))
    seal_vs_history["saved_vector_vs_canonical"] = len(hist_keys.intersection(
        r["canonical_vector"] for r in sealed_rows))
    if any(seal_vs_history.values()):
        raise ValueError("Sealed source intersects historical inventory")
    version_dir = DATA / "manifests" / VERSION
    files = {version_dir/"rows.csv.gz":csv_bytes([r for r in rows if r["partition"]!="sealed_test"],FIELDS,True),
             version_dir/"sealed_rows.csv.gz":csv_bytes(sealed_rows,FIELDS,True),
             version_dir/"groups.csv":csv_bytes(groups,("partition","source","axis","key","benign","malicious"))}
    manifest_hashes = {p.name:digest(v) for p,v in files.items()}
    audit = dict(version=VERSION,seed=SEED,encoder_revision=SNAPSHOT,inventory_rows=len(rows),
                 inputs=inv.inputs,manifests=manifest_hashes,composition=composition,
                 historical_vector_overlap=old,historical_selected_mail_tool_text_overlap=hist_text,
                 active_and_protected_overlap=checks,sealed_vs_inventory_overlap=seal_vs_history,
                 dispositions=dict(Counter(r["reason"] for r in rows)))
    files[BACK/"results/dataset_integrity_audit.json"] = pretty(audit)
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true",help="rebuild and compare every byte without writing")
    args = parser.parse_args()
    files = build()
    for path,content in files.items():
        if path.exists() and path.read_bytes()!=content:
            raise ValueError(f"Frozen output differs: {path}. Investigate before versioning.")
        if args.check and not path.exists():
            raise FileNotFoundError(path)
    for path,content in files.items():
        if not path.exists():
            path.parent.mkdir(parents=True,exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as tmp:
                tmp.write(content)
            Path(tmp.name).rename(path)
        print(path.name,digest(content))


if __name__ == "__main__":
    main()
