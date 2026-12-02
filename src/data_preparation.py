"""Leakage-aware, standard-library-only dataset preparation."""
from __future__ import annotations
import csv, hashlib, ipaddress, json, math, random, re
from collections import Counter, defaultdict
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

COLUMNS = ("URL", "Label")
LABELS = {"good", "bad"}

def normalize_url_for_dedup(value: str) -> str | None:
    """Return conservative duplicate key; never use it to replace source URL."""
    if not isinstance(value, str):
        return None
    raw = value.strip()
    if not raw or any(ord(c) < 32 or c.isspace() for c in raw):
        return None
    try:
        explicit = bool(re.match(r"^[A-Za-z][A-Za-z0-9+.-]*://", raw))
        p = urlsplit(raw if explicit else "//" + raw)
        host = p.hostname
        if not host:
            return None
        host = host.encode("idna").decode("ascii").lower().rstrip(".")
        if not host:
            return None
        try:
            ipaddress.ip_address(host.strip("[]"))
        except ValueError:
            if any(not part or len(part) > 63 for part in host.split(".")):
                return None
        port = p.port
        scheme = p.scheme.lower() if explicit else ""
        if (scheme, port) in {("http", 80), ("https", 443)}:
            port = None
        return urlunsplit((scheme, host + (f":{port}" if port else ""), p.path or "/", p.query, ""))
    except (ValueError, UnicodeError):
        return None

def _hash_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def prepare_dataset(input_path, output_dir, seed=42, test_fraction=0.20):
    if not 0 < test_fraction < 1:
        raise ValueError("test_fraction must be between zero and one")
    source, out = Path(input_path), Path(output_dir)
    with source.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        cols = reader.fieldnames or []
        if len(cols) != 2 or set(cols) != set(COLUMNS):
            raise ValueError(f"Expected exactly {COLUMNS}; found {cols}")
        rows = []
        for n, row in enumerate(reader, 2):
            label = (row.get("Label") or "").strip()
            if label not in LABELS:
                raise ValueError(f"Invalid/missing label at CSV row {n}: {label!r}")
            rows.append({"URL": row.get("URL") or "", "Label": label, "_row": str(n)})
    raw_classes = Counter(r["Label"] for r in rows)
    empty = sum(not r["URL"].strip() for r in rows)
    invalid = sum(normalize_url_for_dedup(r["URL"]) is None for r in rows)
    groups = defaultdict(list)
    for r in rows:
        key = normalize_url_for_dedup(r["URL"])
        if key is not None:
            groups[key].append(r)
    dup_groups = sum(len(g) > 1 for g in groups.values())
    dup_rows = sum(len(g)-1 for g in groups.values() if len(g) > 1)
    conflicts = {k:g for k,g in groups.items() if len({r["Label"] for r in g}) > 1}
    reps = []
    for key, group in groups.items():
        if key not in conflicts:
            r = dict(group[0]); r["_key"] = key; reps.append(r)
    by_label = defaultdict(list)
    for r in reps: by_label[r["Label"]].append(r)
    parts = {"train": [], "test": []}
    rng = random.Random(seed)
    for label in sorted(by_label):
        values = by_label[label]; rng.shuffle(values)
        ntest = math.floor(len(values)*test_fraction + 0.5)
        parts["test"].extend(values[:ntest]); parts["train"].extend(values[ntest:])
    rng.shuffle(parts["train"]); rng.shuffle(parts["test"])
    out.mkdir(parents=True, exist_ok=True)
    for split, values in parts.items():
        with (out/f"{split}.csv").open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=COLUMNS); w.writeheader()
            w.writerows({"URL":r["URL"], "Label":r["Label"]} for r in values)
    manifest = []
    for split, values in parts.items():
        for r in values:
            manifest.append({"source_row":r["_row"], "normalized_url_sha256":hashlib.sha256(r["_key"].encode()).hexdigest(), "label":r["Label"], "split":split})
    with (out/"split_manifest.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["source_row","normalized_url_sha256","label","split"]); w.writeheader(); w.writerows(manifest)
    dist = {s:dict(Counter(r["Label"] for r in v)) for s,v in parts.items()}
    metadata = {"protocol_version":"url-dedup-v1", "source_path":str(source), "source_sha256":_hash_file(source),
        "seed":seed, "test_fraction":test_fraction,
        "conflict_policy":"exclude every row of a normalized URL group with differing labels",
        "duplicate_policy":"retain first same-label source row; report excess rows",
        "normalization":"trim; lowercase scheme/IDNA hostname; remove trailing DNS dot/default port; empty path becomes /; strip fragment; preserve path/query case/order, nondefault port and scheme distinction; allow bare hosts",
        "counts":{"raw_rows":len(rows),"raw_class_distribution":dict(raw_classes),"missing_url":sum(not r["URL"] for r in rows),
        "empty_url":empty,"invalid_url":invalid,"unique_valid_normalized_urls":len(groups),
        "duplicate_url_groups":dup_groups,"duplicate_rows_beyond_first":dup_rows,
        "conflicting_url_groups":len(conflicts),"rows_in_conflicting_groups":sum(map(len,conflicts.values())),
        "modeling_rows":len(reps),"train_rows":len(parts["train"]),"test_rows":len(parts["test"]),
        "partition_class_distributions":dist}}
    (out/"metadata.json").write_text(json.dumps(metadata, indent=2)+"\n", encoding="utf-8")
    return metadata
