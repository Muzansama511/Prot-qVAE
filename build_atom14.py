"""Build the all-atom (atom14) pilot dataset for the proteins in esm2_embeddings/dataset.npz.

That dataset has C-alpha coordinates only. This script downloads each structure (RCSB mmCIF for PDB
ids, the AlphaFold database for AF- ids), takes the same chain and crop, and writes atom14
coordinates aligned residue-for-residue with the existing ESM-2 embeddings.

Run:  python -u build_atom14.py [n_proteins] [workers]      (defaults: all, 12)
Resumable: finished proteins are cached in data/cache/<id>.npz and skipped. The AlphaFold server
rate-limits parallel downloads; rerun with workers=1 to pick up any that failed.
Network: files.rcsb.org and alphafold.ebi.ac.uk. Downloads go to
/Users/deepshah/workspace/tmp/qvae_cif and are deleted after parsing.
Writes data/atom14.npz: xyz (R, 14, 3) float32 Angstrom, mask (R, 14) bool, aatype (R,) int8
(index into ARNDCQEGHILKMFPSTWYV, -1 unknown), offsets (N + 1,), ids, split, ca_rmsd (N,) Angstrom to
the old C-alpha coordinates, name_ok (N,) fraction of residues whose name matches the sequence,
have (N,) bool. R = total residues over all crops.

Index:
  kabsch_rmsd   RMSD after optimal superposition
  fetch         download one structure file
  extract       atom14 coordinates for one chain, cropped to the stored sequence
  process       fetch + extract + choose the chain matching the old coordinates; cache the result
  assemble      merge the cache into data/atom14.npz
  main          run process over all proteins in a thread pool, then assemble
"""
import sys, os, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np, requests, gemmi

SRC = "/Users/deepshah/workspace/esm2_embeddings/dataset.npz"
HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(HERE, "data", "cache")
OUT = os.path.join(HERE, "data", "atom14.npz")
TMP = "/Users/deepshah/workspace/tmp/qvae_cif"

ATOM14 = {
    "A": "N CA C O CB", "R": "N CA C O CB CG CD NE CZ NH1 NH2", "N": "N CA C O CB CG OD1 ND2",
    "D": "N CA C O CB CG OD1 OD2", "C": "N CA C O CB SG", "Q": "N CA C O CB CG CD OE1 NE2",
    "E": "N CA C O CB CG CD OE1 OE2", "G": "N CA C O", "H": "N CA C O CB CG ND1 CD2 CE1 NE2",
    "I": "N CA C O CB CG1 CG2 CD1", "L": "N CA C O CB CG CD1 CD2", "K": "N CA C O CB CG CD CE NZ",
    "M": "N CA C O CB CG SD CE", "F": "N CA C O CB CG CD1 CD2 CE1 CE2 CZ", "P": "N CA C O CB CG CD",
    "S": "N CA C O CB OG", "T": "N CA C O CB OG1 CG2",
    "W": "N CA C O CB CG CD1 CD2 NE1 CE2 CE3 CZ2 CZ3 CH2",
    "Y": "N CA C O CB CG CD1 CD2 CE1 CE2 CZ OH", "V": "N CA C O CB CG1 CG2",
}
ATOM14 = {k: v.split() for k, v in ATOM14.items()}
THREE = dict(A="ALA", R="ARG", N="ASN", D="ASP", C="CYS", Q="GLN", E="GLU", G="GLY", H="HIS", I="ILE",
             L="LEU", K="LYS", M="MET", F="PHE", P="PRO", S="SER", T="THR", W="TRP", Y="TYR", V="VAL")
AA = "ARNDCQEGHILKMFPSTWYV"


def kabsch_rmsd(a, b):
    """RMSD in Angstrom between point sets a, b (n, 3) after optimal rigid superposition."""
    a = a - a.mean(0); b = b - b.mean(0)
    u, s, vt = np.linalg.svd(a.T @ b)
    d = np.sign(np.linalg.det(u @ vt))
    s[-1] *= d
    return float(np.sqrt(max((a ** 2).sum() + (b ** 2).sum() - 2 * s.sum(), 0) / len(a)))


def fetch(pid):
    """Download the structure for id pid into TMP and return its path. PDB ids use the first four
    characters; AF- ids try AlphaFold database versions 4 then 6. Retries, backing off on HTTP 429.
    Raises RuntimeError if nothing could be downloaded."""
    if pid.startswith("AF-"):
        acc = pid[3:].split("_")[0]
        urls = [f"https://alphafold.ebi.ac.uk/files/AF-{acc}-F1-model_v{v}.cif" for v in (4, 6)]
    else:
        urls = [f"https://files.rcsb.org/download/{pid[:4]}.cif.gz"]
    err = None
    for url in urls:
        for attempt in range(6):
            try:
                r = requests.get(url, timeout=60, headers={"User-Agent": "python-requests"})
                if r.status_code == 404:
                    err = "404"; break
                if r.status_code == 429:
                    err = "429"; time.sleep(10 * (attempt + 1)); continue
                r.raise_for_status()
                path = os.path.join(TMP, pid + (".cif.gz" if url.endswith(".gz") else ".cif"))
                with open(path, "wb") as f:
                    f.write(r.content)
                return path
            except Exception as e:
                err = repr(e)
    raise RuntimeError(f"download failed: {err}")


def extract(span, seq, crop_start):
    """Read one chain (a gemmi residue span) into atom14. seq is the cropped sequence and
    crop_start its offset in the full chain; a residue with 1-based sequence number s lands at
    position s - 1 - crop_start. Selenomethionine is read as MET; any other residue whose name does
    not match the sequence letter keeps backbone and CB only. With alternate locations the highest
    occupancy wins. Returns xyz (L, 14, 3), mask (L, 14), fraction of residues whose name matched."""
    L = len(seq)
    xyz = np.zeros((L, 14, 3), np.float32); mask = np.zeros((L, 14), bool)
    occ = np.full((L, 14), -1.0); seen = {}; name_ok = 0; n_res = 0
    for res in span:
        if res.label_seq is None:
            continue
        j = res.label_seq - 1 - crop_start
        if not 0 <= j < L or seen.get(j, res.name) != res.name:
            continue
        seen[j] = res.name
        letter = seq[j]
        if letter not in ATOM14:
            names = ATOM14["G"]
        else:
            names = ATOM14[letter]
            ok = res.name == THREE[letter] or (res.name == "MSE" and letter == "M")
            if not ok:
                names = names[:5]
        n_res += 1; name_ok += letter in THREE and res.name in (THREE[letter], "MSE")
        for atom in res:
            nm = "SD" if (res.name == "MSE" and atom.name == "SE") else atom.name
            if nm in names:
                k = names.index(nm)
                if atom.occ > occ[j, k]:
                    occ[j, k] = atom.occ; xyz[j, k] = atom.pos.tolist(); mask[j, k] = True
    return xyz, mask, name_ok / max(n_res, 1)


def process(args):
    """Build one protein. args = (id, cropped sequence, crop_start, old C-alpha coordinates (n, 3),
    their 1-based sequence numbers). Tries every chain of the entity and keeps the one whose C-alphas
    superpose best onto the old coordinates. Writes data/cache/<id>.npz and returns (id, message);
    the message starts with FAIL on error. Deletes the downloaded file."""
    pid, seq, crop_start, ref_ca, seqidx = args
    out = os.path.join(CACHE, pid + ".npz")
    if os.path.exists(out):
        return pid, "cached"
    path = None
    try:
        path = fetch(pid)
        st = gemmi.read_structure(path)
        st.setup_entities()
        model = st[0]
        ent_name = "1" if pid.startswith("AF-") else pid.split("_")[1]
        subs = [s for e in st.entities if e.name == ent_name for s in e.subchains]
        if not subs:
            subs = [s for e in st.entities if e.entity_type == gemmi.EntityType.Polymer for s in e.subchains]
        best = None
        for sub in subs:
            xyz, mask, name_ok = extract(model.get_subchain(sub), seq, crop_start)
            rmsd = 99.0
            for off in (0, crop_start):
                idx = seqidx - 1 - off
                if idx.min() >= 0 and idx.max() < len(seq) and mask[idx, 1].all():
                    rmsd = min(rmsd, kabsch_rmsd(xyz[idx, 1], ref_ca))
            key = (rmsd, -mask.sum())
            if best is None or key < best[0]:
                best = (key, xyz, mask, name_ok, sub)
        if best is None:
            raise RuntimeError("no polymer chain found")
        (rmsd, _), xyz, mask, name_ok, sub = best
        np.savez(out, xyz=xyz, mask=mask, ca_rmsd=rmsd, name_ok=name_ok, chain=sub)
        return pid, f"ok rmsd={rmsd:.3f} name_ok={name_ok:.2f}"
    except Exception as e:
        return pid, "FAIL " + repr(e)[:200]
    finally:
        if path and os.path.exists(path):
            os.remove(path)


def assemble(z):
    """Merge data/cache into data/atom14.npz in the order of the source dataset z, and print how
    many proteins match the old C-alpha coordinates."""
    ids, seqs = z["ids"], z["seqs"]
    lens = np.array([len(s) for s in seqs]); off = np.concatenate([[0], np.cumsum(lens)])
    xyz = np.zeros((off[-1], 14, 3), np.float32); mask = np.zeros((off[-1], 14), bool)
    aatype = np.array([AA.find(c) for s in seqs for c in s], np.int8)
    ca_rmsd = np.full(len(ids), np.nan, np.float32); name_ok = np.zeros(len(ids), np.float32)
    have = np.zeros(len(ids), bool)
    for i, pid in enumerate(ids):
        p = os.path.join(CACHE, pid + ".npz")
        if os.path.exists(p):
            c = np.load(p)
            xyz[off[i]:off[i + 1]] = c["xyz"]; mask[off[i]:off[i + 1]] = c["mask"]
            ca_rmsd[i] = c["ca_rmsd"]; name_ok[i] = c["name_ok"]; have[i] = True
    np.savez_compressed(OUT, xyz=xyz, mask=mask, aatype=aatype, offsets=off, ids=ids, split=z["split"],
                        ca_rmsd=ca_rmsd, name_ok=name_ok, have=have)
    print(f"assembled {have.sum()}/{len(ids)} proteins, {off[-1]} residues, "
          f"{mask[:, 1].sum()} with CA -> {OUT}", flush=True)
    good = ca_rmsd < 0.2
    print(f"CA match to old dataset: <0.2A {good.sum()}, 0.2-1A {((ca_rmsd >= 0.2) & (ca_rmsd < 1)).sum()}, "
          f">=1A or unmatched {(have & ~(ca_rmsd < 1)).sum()}", flush=True)


def main():
    """Run process over the first n proteins with a thread pool, logging failures and every 200th
    protein, then assemble."""
    os.makedirs(CACHE, exist_ok=True); os.makedirs(TMP, exist_ok=True)
    z = np.load(SRC, allow_pickle=True)
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else len(z["ids"])
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 12
    z = {k: z[k] for k in ("ids", "seqs", "crop_start", "xyz", "seqidx", "offsets", "split")}
    o = z["offsets"]
    jobs = [(str(z["ids"][i]), str(z["seqs"][i]), int(z["crop_start"][i]), z["xyz"][o[i]:o[i + 1]],
             z["seqidx"][o[i]:o[i + 1]].astype(int)) for i in range(limit)]
    n = 0
    with ThreadPoolExecutor(workers) as ex:
        for pid, msg in ex.map(process, jobs):
            n += 1
            if msg.startswith("FAIL") or n % 200 == 0:
                print(n, pid, msg, flush=True)
    assemble(z)


if __name__ == "__main__":
    main()
