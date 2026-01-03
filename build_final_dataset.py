import re
import argparse
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd

# -----------------------------
# GTF helpers
# -----------------------------
_ATTR_RE = re.compile(r'\s*([^ ]+)\s+"([^"]+)"\s*;?')

def parse_gtf_attributes(attr_str: str) -> Dict[str, str]:
    d: Dict[str, str] = {}
    for field in attr_str.strip().split(";"):
        field = field.strip()
        if not field:
            continue
        m = _ATTR_RE.match(field + ";")
        if m:
            d[m.group(1)] = m.group(2)
        else:
            parts = field.split()
            if len(parts) >= 2:
                d[parts[0]] = parts[1].strip('"')
    return d

@dataclass
class GeneInfo:
    gene_id: str
    chrom: str
    strand: str
    start: int
    end: int
    gene_type: Optional[str]

    @property
    def length(self) -> int:
        return max(0, self.end - self.start + 1)

def merge_intervals(intervals: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
    if not intervals:
        return []
    intervals = sorted(intervals)
    out = []
    s0, e0 = intervals[0]
    for s, e in intervals[1:]:
        if s <= e0 + 1:
            e0 = max(e0, e)
        else:
            out.append((s0, e0))
            s0, e0 = s, e
    out.append((s0, e0))
    return out

def gtf_to_gene_features(gtf_path: str) -> pd.DataFrame:
    genes: Dict[str, GeneInfo] = {}
    exons: Dict[str, List[Tuple[int, int]]] = {}

    gene_type_keys = ("gene_type", "gene_biotype", "biotype")

    with open(gtf_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line or line.startswith("#"):
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 9:
                continue
            chrom, _, feature, start_s, end_s, _, strand, _, attrs_s = parts
            attrs = parse_gtf_attributes(attrs_s)
            gid = attrs.get("gene_id")
            if not gid:
                continue

            start, end = int(start_s), int(end_s)

            if feature == "gene":
                gtype = None
                for k in gene_type_keys:
                    if k in attrs:
                        gtype = attrs[k]
                        break
                genes[gid] = GeneInfo(gid, chrom, strand, start, end, gtype)

            elif feature == "exon":
                exons.setdefault(gid, []).append((start, end))

    rows = []
    for gid, g in genes.items():
        mex = merge_intervals(exons.get(gid, []))
        exon_lengths = [e - s + 1 for s, e in mex]
        exonic_len = int(sum(exon_lengths))
        gene_len = g.length
        intronic_len = max(0, gene_len - exonic_len)

        rows.append({
            "gene_id": gid,
            "gene_id_base": gid.split(".")[0],
            "chrom": g.chrom,
            "strand": g.strand,
            "gene_start": g.start,
            "gene_end": g.end,
            "gene_length": gene_len,
            "exon_count": len(mex),
            "exonic_length": exonic_len,
            "intronic_length": intronic_len,
            "exon_mean_length": float(np.mean(exon_lengths)) if exon_lengths else 0.0,
            "exon_median_length": float(np.median(exon_lengths)) if exon_lengths else 0.0,
            "exon_max_length": int(np.max(exon_lengths)) if exon_lengths else 0,
            "exonic_fraction": float(exonic_len / gene_len) if gene_len > 0 else 0.0,
            "gene_type": g.gene_type
        })

    return pd.DataFrame(rows)

def map_label(gene_type: Optional[str]) -> str:
    if gene_type is None:
        return "other"

    gt = str(gene_type)

    if gt == "protein_coding":
        return "protein_coding"

    # Common GENCODE/Ensembl long non-coding RNA family
    lnc_like = {
        "lncRNA",  # just in case
        "lincRNA",
        "antisense",
        "processed_transcript",
        "sense_intronic",
        "sense_overlapping",
        "3prime_overlapping_ncRNA",
        "bidirectional_promoter_lncRNA",
        "non_coding",
        "macro_lncRNA",
    }

    if gt in lnc_like:
        return "lncRNA"

    return "other"


# -----------------------------
# Main
# -----------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gtf", required=True, help="human.gene_sums.G029.gtf")
    ap.add_argument("--expr", required=True, help="expression_features.csv")
    ap.add_argument("--out", default="final_dataset.csv")
    args = ap.parse_args()

    print("[1/3] Loading expression features...")
    expr = pd.read_csv(args.expr)
    if "gene_id" not in expr.columns:
        raise ValueError("expression_features.csv must contain column 'gene_id'")
    expr["gene_id_base"] = expr["gene_id"].astype(str).str.split(".").str[0]

    print("[2/3] Parsing GTF and building structure features...")
    gtf = gtf_to_gene_features(args.gtf)
    gtf["label"] = gtf["gene_type"].apply(map_label)
   


    print("[3/3] Merging...")
    final = gtf.merge(expr, on="gene_id_base", how="inner", suffixes=("_gtf", "_expr"))
    print(gtf["gene_type"].value_counts().head(30))
    # Prefer one canonical gene_id column
    final["gene_id"] = final["gene_id_gtf"]
    drop_cols = [c for c in ["gene_id_gtf", "gene_id_expr"] if c in final.columns]
    final = final.drop(columns=drop_cols)

    # Basic sanity prints
    print("Final shape:", final.shape)
    print("Label counts:\n", final["label"].value_counts())

    final.to_csv(args.out, index=False)
    print("Saved:", args.out)

if __name__ == "__main__":
    main()
