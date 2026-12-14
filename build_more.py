"""Build a second, larger protein set for training the generator: new PDB chains that share no 30%
sequence-identity cluster with any PDB protein of the pilot set (so none is related to the pilot's
validation or test proteins by that measure), in the same file formats as the pilot set.

Each protein is a crop of at most 99 residues of one chain, with atom14 coordinates and ESM-2 650M
layer-33 embeddings computed on the full chain and then sliced, exactly as for the pilot set.

Run from the project folder (it imports build_atom14.py from there):
    python -u build_more.py select [n_candidates]     choose chains          -> data/more/sel.json
    python -u build_more.py fetch [workers]           download and crop      -> data/more/cache/<id>.npz
    python -u build_more.py assemble [n_proteins]     merge                  -> data/more/atom14.npz
    python -u build_more.py embed                     ESM-2 on MPS           -> data/more/esm.npz
    python -u build_more.py all [n_proteins]          the four steps in order (default 10000)
Every step is resumable or cheap to repeat. Network: search.rcsb.org, data.rcsb.org, files.rcsb.org.
Downloads go to /Users/deepshah/workspace/tmp/qvae_cif and are deleted after parsing.

data/more/atom14.npz has the fields of data/atom14.npz (xyz, mask, aatype, offsets, ids, split = all
'train', ca_rmsd = 0, name_ok, have = True) plus seqs, full_seqs and crop_start.
data/more/esm.npz: emb (R, 1280) float16 and offsets (N + 1,), as in esm2_embeddings/esm.npz.

Index:
  search      one representative chain per 30% sequence cluster from the RCSB search service
  entities    sequence, chain names and cluster ids of PDB entities from the RCSB data service
  select      search, drop clusters already in the pilot set, write the candidate list
  process     download one entry, read the chain into atom14, choose the crop, cache it
  fetch       run process over the candidates in a thread pool
  assemble    merge the cache into data/more/atom14.npz
  embed       ESM-2 650M embeddings for the assembled proteins
  main        dispatch on the first argument
"""
import sys, os, json, zlib
from concurrent.futures import ThreadPoolExecutor
import numpy as np, requests, gemmi
import build_atom14 as ba

HERE = os.getcwd()
MORE = os.path.join(HERE, "data", "more")
CACHE = os.path.join(MORE, "cache")
SEL = os.path.join(MORE, "sel.json")
OUT = os.path.join(MORE, "atom14.npz")
ESM_OUT = os.path.join(MORE, "esm.npz")
PILOT = "/Users/deepshah/workspace/esm2_embeddings/dataset.npz"
LMAX = 99


def search(min_len=40, max_len=400, max_res=2.5):
    """Ids ('1ABC_1') of one representative protein entity per 30% sequence-identity cluster, among
    X-ray entries at max_res Angstrom or better with min_len..max_len residues. Returns a list."""
    def term(attr, op, val):
        return {"type": "terminal", "service": "text", "parameters": {"attribute": attr, "operator": op, "value": val}}
    q = {"query": {"type": "group", "logical_operator": "and", "nodes": [
            term("entity_poly.rcsb_entity_polymer_type", "exact_match", "Protein"),
            term("entity_poly.rcsb_sample_sequence_length", "range",
                 {"from": min_len, "to": max_len, "include_lower": True, "include_upper": True}),
            term("rcsb_entry_info.resolution_combined", "less_or_equal", max_res),
            term("exptl.method", "exact_match", "X-RAY DIFFRACTION")]},
         "return_type": "polymer_entity",
         "request_options": {"group_by": {"aggregation_method": "sequence_identity", "similarity_cutoff": 30,
                                          "ranking_criteria_type": {"sort_by": "rcsb_entry_info.resolution_combined",
                                                                    "direction": "asc"}},
                             "group_by_return_type": "representatives", "paginate": {"start": 0, "rows": 5000}}}
    ids = []
    while True:
        r = requests.post("https://search.rcsb.org/rcsbsearch/v2/query", json=q, timeout=300)
        if r.status_code == 204:
            break
        r.raise_for_status()
        got = [x["identifier"] for x in r.json()["result_set"]]
        ids += got
        if len(got) < 5000:
            break
        q["request_options"]["paginate"]["start"] += 5000
    return ids


def entities(ids):
    """Look up PDB entities. Returns {id: (sequence, [chain names], {30% cluster ids})}; ids the
    service does not know are absent."""
    out = {}
    for s in range(0, len(ids), 100):
        lst = ",".join('"%s"' % i for i in ids[s:s + 100])
        g = ("{ polymer_entities(entity_ids:[%s]) { rcsb_id entity_poly { pdbx_seq_one_letter_code_can } "
             "rcsb_polymer_entity_container_identifiers { asym_ids } "
             "rcsb_polymer_entity_group_membership { group_id aggregation_method similarity_cutoff } } }" % lst)
        for attempt in range(5):
            try:
                r = requests.post("https://data.rcsb.org/graphql", json={"query": g}, timeout=300)
                r.raise_for_status()
                rows = r.json()["data"]["polymer_entities"]
                break
            except Exception:
                rows = []
        for e in rows or []:
            if not e or not e["entity_poly"]:
                continue
            groups = {m["group_id"] for m in (e["rcsb_polymer_entity_group_membership"] or [])
                      if m["aggregation_method"] == "sequence_identity" and m["similarity_cutoff"] == 30}
            out[e["rcsb_id"]] = (e["entity_poly"]["pdbx_seq_one_letter_code_can"].replace("\n", ""),
                                 e["rcsb_polymer_entity_container_identifiers"]["asym_ids"], groups)
    return out


def select(n):
    """Write data/more/sel.json: up to n candidate chains [{id, seq, chain}] whose 30% cluster
    contains no PDB protein of the pilot set (pilot ids are reduced to entry_entity, dropping any
    '_crop' suffix), and prints the counts. Chains with a letter outside
    the 20 standard amino acids in more than 2% of positions are dropped."""
    os.makedirs(MORE, exist_ok=True)
    pilot = sorted({"_".join(str(i).split("_")[:2]) for i in np.load(PILOT, allow_pickle=True)["ids"]
                    if not str(i).startswith("AF-")})
    found = entities(pilot)
    print(f"pilot PDB entities {len(pilot)}, resolved by the data service {len(found)}", flush=True)
    used = set()
    for seq, chains, groups in found.values():
        used |= groups
    print(f"pilot clusters at 30% identity: {len(used)}", flush=True)
    reps = search()
    print(f"cluster representatives from search: {len(reps)}", flush=True)
    info = entities(reps)
    sel = []
    n_used = n_odd = 0
    for pid in reps:
        if pid not in info:
            continue
        seq, chains, groups = info[pid]
        if not groups or groups & used:
            n_used += 1; continue
        if sum(c not in ba.AA for c in seq) > 0.02 * len(seq) or not 40 <= len(seq) <= 400:
            n_odd += 1; continue
        used |= groups
        sel.append({"id": pid, "seq": seq, "chain": chains[0]})
    print(f"dropped: {n_used} in a pilot cluster or without cluster, {n_odd} odd sequence; kept {len(sel)}", flush=True)
    rng = np.random.default_rng(0); rng.shuffle(sel)
    json.dump(sel[:n], open(SEL, "w"))
    print(f"wrote {min(n, len(sel))} candidates -> {SEL}", flush=True)


def process(c):
    """Build one candidate c = {id, seq, chain}: download the entry, read the chain into atom14 over
    the full sequence, and keep the 99-residue window with the most resolved residues (ties and
    near-ties, within 2 residues of the best, broken pseudo-randomly from the id). Writes
    data/more/cache/<id>.npz (xyz, mask, crop_start, name_ok, n_resolved) and returns (id, message);
    the message starts with FAIL on error. Deletes the downloaded file."""
    pid, seq = c["id"], c["seq"]
    out = os.path.join(CACHE, pid + ".npz")
    if os.path.exists(out):
        return pid, "cached"
    path = None
    try:
        path = ba.fetch(pid)
        st = gemmi.read_structure(path); st.setup_entities()
        xyz, mask, name_ok = ba.extract(st[0].get_subchain(c["chain"]), seq, 0)
        res = mask[:, :3].all(1)
        start = 0
        if len(seq) > LMAX:
            win = np.convolve(res.astype(int), np.ones(LMAX, int), "valid")
            good = np.where(win >= win.max() - 2)[0]
            start = int(good[zlib.crc32(pid.encode()) % len(good)])
        sl = slice(start, start + LMAX)
        np.savez(out, xyz=xyz[sl], mask=mask[sl], crop_start=start, name_ok=name_ok, n_resolved=int(res[sl].sum()))
        return pid, f"ok start={start} resolved={int(res[sl].sum())} name_ok={name_ok:.2f}"
    except Exception as e:
        return pid, "FAIL " + repr(e)[:200]
    finally:
        if path and os.path.exists(path):
            os.remove(path)


def fetch(workers):
    """Run process over all candidates in sel.json with a thread pool; prints failures, every 500th
    protein and the totals."""
    os.makedirs(CACHE, exist_ok=True); os.makedirs(ba.TMP, exist_ok=True)
    sel = json.load(open(SEL))
    n = fail = 0
    with ThreadPoolExecutor(workers) as ex:
        for pid, msg in ex.map(process, sel):
            n += 1; fail += msg.startswith("FAIL")
            if msg.startswith("FAIL") or n % 500 == 0:
                print(n, pid, msg, flush=True)
    print(f"fetched {n - fail}/{n}, failed {fail}", flush=True)


def assemble(n):
    """Merge the cache into data/more/atom14.npz, keeping the first n candidates that were built,
    have at least 40 resolved residues in the crop and whose residue names agree with the sequence
    in more than 90% of residues."""
    sel = json.load(open(SEL))
    ids, seqs, fulls, starts, xs, ms, oks = [], [], [], [], [], [], []
    for c in sel:
        p = os.path.join(CACHE, c["id"] + ".npz")
        if not os.path.exists(p) or len(ids) >= n:
            continue
        z = np.load(p)
        if int(z["n_resolved"]) < 40 or float(z["name_ok"]) <= 0.9:
            continue
        s = int(z["crop_start"])
        ids.append(c["id"]); fulls.append(c["seq"]); seqs.append(c["seq"][s:s + LMAX]); starts.append(s)
        xs.append(z["xyz"]); ms.append(z["mask"]); oks.append(float(z["name_ok"]))
    off = np.concatenate([[0], np.cumsum([len(s) for s in seqs])])
    aatype = np.array([ba.AA.find(ch) for s in seqs for ch in s], np.int8)
    np.savez_compressed(OUT, xyz=np.concatenate(xs), mask=np.concatenate(ms), aatype=aatype, offsets=off,
                        ids=np.array(ids), split=np.array(["train"] * len(ids)), ca_rmsd=np.zeros(len(ids), np.float32),
                        name_ok=np.array(oks, np.float32), have=np.ones(len(ids), bool), seqs=np.array(seqs),
                        full_seqs=np.array(fulls), crop_start=np.array(starts, np.int32))
    print(f"assembled {len(ids)} proteins, {off[-1]} residues, {np.concatenate(ms)[:, 1].sum()} with CA -> {OUT}", flush=True)


def embed():
    """ESM-2 650M (esm2_t33_650M_UR50D) layer-33 embeddings for every protein in data/more/atom14.npz:
    the full chain is embedded (letters outside the 20 standard ones become X) and the crop is sliced
    out. Runs on MPS, one chain at a time, longest first. Writes data/more/esm.npz."""
    import torch, esm
    z = np.load(OUT, allow_pickle=True)
    fulls, starts, off = z["full_seqs"], z["crop_start"], z["offsets"]
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    model, alphabet = esm.pretrained.esm2_t33_650M_UR50D()
    model = model.to(dev).eval(); conv = alphabet.get_batch_converter()
    emb = np.zeros((off[-1], 1280), np.float16)
    order = np.argsort([-len(s) for s in fulls])
    with torch.no_grad():
        for k, i in enumerate(order):
            seq = "".join(ch if ch in ba.AA else "X" for ch in str(fulls[i]))
            _, _, tok = conv([("p", seq)])
            rep = model(tok.to(dev), repr_layers=[33])["representations"][33][0, 1:-1]
            L = off[i + 1] - off[i]
            emb[off[i]:off[i + 1]] = rep[starts[i]:starts[i] + L].float().cpu().numpy().astype(np.float16)
            if (k + 1) % 500 == 0:
                print(f"embedded {k + 1}/{len(order)}", flush=True)
    np.savez(ESM_OUT, emb=emb, offsets=off)
    print(f"wrote {emb.shape} -> {ESM_OUT}", flush=True)


def main():
    """Dispatch: select | fetch | assemble | embed | all (see the file header)."""
    step = sys.argv[1]; arg = int(sys.argv[2]) if len(sys.argv) > 2 else None
    if step in ("select", "all"):
        select(int((arg or 10000) * 1.15) if step == "all" else (arg or 11500))
    if step in ("fetch", "all"):
        fetch(8 if step == "all" else (arg or 8))
    if step in ("assemble", "all"):
        assemble(arg or 10000)
    if step in ("embed", "all"):
        embed()


if __name__ == "__main__":
    main()
