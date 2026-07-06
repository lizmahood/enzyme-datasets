#!/usr/bin/env python3
"""
Reformat Supplementary Data 3 from Koper et al. 2025 Nature Plants
"Mapping multi-substrate specificity of Arabidopsis aminotransferases" into
full and donor-specific binary CSVs.

Each enzyme block is a 16 x 7 numeric matrix (acceptors x donors) with fixed
substrate order from ACCEPTOR_SUBSTRATES and DONOR_SUBSTRATES. Cells marked
with a diagonal slash in Excel are untested and are omitted.

Outputs:
  ~ koper_at_all_binary.csv  (SEQ, SUBSTRATES, Activity)
  ~ koper_at_donor_specific/<donor>_binary.csv and metadata

Usage (while in repo root): 
    python bin/reformat_koper_aminotransferases.py \
        --input data/raw/koper_aminotransferases/41477_2025_2095_MOESM4_ESM.xlsx \
        --outdir data/processed/ \
        --sequence-map data/raw/koper_aminotransferases/41477_2025_2095_MOESM2_ESM.xlsx
"""

from __future__ import annotations

import argparse
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import pandas as pd
from file_utils import drop_rows_without_seq
from openpyxl import load_workbook
from openpyxl.cell.cell import Cell
from openpyxl.worksheet.worksheet import Worksheet

# Product names (keys); SMILES are for the corresponding substrates.
ACCEPTOR_SUBSTRATES: Dict[str, str] = {
    "Glu": "C(CC(=O)O)C(=O)C(=O)O",
    "Asp": "C(C(=O)C(=O)O)C(=O)O",
    "Ala": "CC(=O)C(=O)[O-]",
    "Ser": "C(C(=O)C(=O)O)O",
    "Gly": "C(=O)C(=O)O",
    "αABA": "CCC(=O)C(=O)O",
    "Leu": "CC(C)CC(=O)C(=O)O",
    "Ile": "CCC(C)C(=O)C(=O)[O-]",
    "Val": "CC(C)C(=O)C(=O)[O-]",
    "Met": "CSCCC(=O)C(=O)O",
    "αAAD": "C(CC(=O)C(=O)O)CC(=O)O",
    "His": "C1=C(NC=N1)CC(=O)C(=O)O",
    "AGN": "C1=CC(C=CC1O)(CC(=O)C(=O)O)C(=O)O",
    "Phe": "C1=CC=C(C=C1)CC(=O)C(=O)O",
    "Tyr": "C1=CC(=CC=C1CC(=O)C(=O)O)O",
    "Trp": "C1=CC=C2C(=C1)C(=CN2)CC(=O)C(=O)O",
}

DONOR_SUBSTRATES: Dict[str, str] = {
    "Glu": "C(CC(=O)O)[C@@H](C(=O)O)N",
    "Ala": "C[C@@H](C(=O)O)N",
    "Met": "CSCC[C@@H](C(=O)O)N",
    "Phe": "C1=CC=C(C=C1)C[C@@H](C(=O)O)N",
    "Gln": "C(CC(=O)N)[C@@H](C(=O)O)N",
    "Arg": "C(C[C@@H](C(=O)O)N)CN=C(N)N",
    "GABA": "C(CC(=O)O)CN",
}

ACCEPTOR_NAMES: List[str] = list(ACCEPTOR_SUBSTRATES.keys())
DONOR_NAMES: List[str] = list(DONOR_SUBSTRATES.keys())
EXPECTED_N_ROWS = len(ACCEPTOR_NAMES)
EXPECTED_N_COLS = len(DONOR_NAMES)


@dataclass
class Block:
    """
    Each enzyme in the worksheet has a 16 row, 7 col block
    Get info per-block
    """

    enzyme: str
    gene_id: str
    header_row: int
    gene_row: int
    data_start_row: int
    data_end_row: int
    donor_row: int
    start_col: int
    end_col: int


def norm_str(x) -> str:
    """
    Collapse whitespace and strip a cell value

    Args:
        x: Raw cell value

    Returns:
        str: Normalized string, or empty string if None
    """

    if x is None:
        return ""
    return re.sub(r"\s+", " ", str(x)).strip()


def safe_filename(s: str) -> str:
    """
    Make a filesystem-safe name from a donor label

    Args:
        s: Raw label

    Returns:
        str: Sanitized filename stem
    """

    s = norm_str(s)
    s = re.sub(r"[^A-Za-z0-9_.-]+", "_", s)
    return s.strip("_") or "unknown"


def is_gene_id(s: str) -> bool:
    """
    Check whether text contains an Arabidopsis AGI-style ID

    Args:
        s: Text to search

    Returns:
        bool: True if an ATxGxxxxx pattern is present
    """

    return bool(re.search(r"AT\dG\d+", norm_str(s), flags=re.I))


def extract_gene_id(s: str) -> str:
    """
    Pull the first AGI gene ID from text

    Args:
        s: Text that may contain a gene ID

    Returns:
        str: Uppercase gene ID, or normalized full string if none found
    """

    m = re.search(r"AT\dG\d+", norm_str(s), flags=re.I)
    return m.group(0).upper() if m else norm_str(s)


def is_number(x) -> bool:
    """
    Test whether a value is numeric (int/float or parseable string)

    Args:
        x: Cell value

    Returns:
        bool: True if numeric
    """

    if x is None:
        return False
    if isinstance(x, (int, float)) and not isinstance(x, bool):
        return not (isinstance(x, float) and math.isnan(x))
    s = norm_str(x)
    if s == "":
        return False
    try:
        float(s)
        return True
    except ValueError:
        return False


def to_float(x) -> Optional[float]:
    """
    Coerce a cell value to float

    Args:
        x: Cell value

    Returns:
        Optional[float]: Parsed float, or None if missing or invalid
    """

    if x is None:
        return None
    if isinstance(x, (int, float)) and not isinstance(x, bool):
        if isinstance(x, float) and math.isnan(x):
            return None
        return float(x)
    s = norm_str(x)
    if s == "":
        return None
    try:
        return float(s)
    except ValueError:
        return None


def cell_has_diagonal_slash(cell: Cell) -> bool:
    """
    Return True if an Excel cell has diagonal slash formatting.

    Args:
        cell: openpyxl Cell

    Returns:
        bool: True if diagonal border indicates an untested cell
    """

    b = cell.border
    if b is None:
        return False
    diag_style = b.diagonal.style if b.diagonal is not None else None
    return bool((b.diagonalUp or b.diagonalDown) and diag_style)


def row_numeric_count(ws: Worksheet, row: int, c0: int, c1: int) -> int:
    """
    Count numeric values in a worksheet row span

    Args:
        ws: Worksheet
        row: 1-based row index
        c0: First column (inclusive)
        c1: Last column (inclusive)

    Returns:
        int: Number of numeric cells
    """

    return sum(
        1 for c in range(c0, c1 + 1) if is_number(ws.cell(row=row, column=c).value)
    )


def row_string_count(ws: Worksheet, row: int, c0: int, c1: int) -> int:
    """
    Count non-empty non-numeric strings in a row span.

    Args:
        ws: Worksheet
        row: 1-based row index
        c0: First column (inclusive)
        c1: Last column (inclusive)

    Returns:
        int: Number of label-like cells
    """

    n = 0
    for c in range(c0, c1 + 1):
        v = ws.cell(row=row, column=c).value
        if v is not None and norm_str(v) and not is_number(v):
            n += 1
    return n


def first_nonempty_in_row(ws: Worksheet, row: int, c0: int, c1: int) -> str:
    """
    Join non-empty cell text in a row span

    Args:
        ws: Worksheet.
        row: 1-based row index
        c0: First column (inclusive)
        c1: Last column (inclusive)

    Returns:
        str: Space-joined cell text
    """

    vals = []
    for c in range(c0, c1 + 1):
        s = norm_str(ws.cell(row=row, column=c).value)
        if s:
            vals.append(s)
    return " ".join(vals)


def validate_block_size(block: Block) -> None:
    """
    Require a 16 x 7 data matrix for each enzyme block

    Args:
        block: Parsed block metadata

    Raises:
        ValueError: If row or column count does not match EXPECTED_N_ROWS/COLS
    """

    nrows = block.data_end_row - block.data_start_row + 1
    ncols = block.end_col - block.start_col + 1
    if nrows != EXPECTED_N_ROWS or ncols != EXPECTED_N_COLS:
        raise ValueError(
            f"Block {block.enzyme!r} ({block.gene_id}) at row {block.header_row} "
            f"has data size {nrows}x{ncols}, expected {EXPECTED_N_ROWS}x{EXPECTED_N_COLS}."
        )


def detect_blocks(ws: Worksheet) -> List[Block]:
    """
    Find per-enzyme tables from merged header cells and gene IDs

    Only merged regions with width EXPECTED_N_COLS (7) are considered. Each
    candidate must yield a 16-row numeric matrix; otherwise ValueError is raised

    Args:
        ws: Activity worksheet (e.g. Data S3)

    Returns:
        List[Block]: Blocks sorted top-to-bottom, left-to-right
    """

    blocks: List[Block] = []
    seen: set[Tuple[int, int, int]] = set()

    for mr in ws.merged_cells.ranges:
        width = mr.max_col - mr.min_col + 1
        if width != EXPECTED_N_COLS:
            continue

        r = mr.min_row
        c0, c1 = mr.min_col, mr.max_col
        enzyme = norm_str(ws.cell(r, c0).value)
        gene_text = first_nonempty_in_row(ws, r + 1, c0, c1)
        if not enzyme or not is_gene_id(gene_text):
            continue

        gene_id = extract_gene_id(gene_text)
        data_start = r + 2
        donor_row = None
        data_end = None

        for rr in range(data_start, min(ws.max_row, data_start + 40) + 1):
            n_num = row_numeric_count(ws, rr, c0, c1)
            n_str = row_string_count(ws, rr, c0, c1)
            if n_str >= max(2, width // 2) and n_num <= max(1, width // 4):
                donor_row = rr
                data_end = rr - 1
                break

        if donor_row is None:
            last_numeric = None
            for rr in range(data_start, min(ws.max_row, data_start + 40) + 1):
                if row_numeric_count(ws, rr, c0, c1) >= max(2, width // 3):
                    last_numeric = rr
                elif last_numeric is not None:
                    break
            if last_numeric is None:
                continue
            data_end = last_numeric
            donor_row = last_numeric + 1

        key = (r, c0, c1)
        if key in seen:
            continue
        seen.add(key)

        block = Block(
            enzyme, gene_id, r, r + 1, data_start, data_end, donor_row, c0, c1
        )
        validate_block_size(block)
        blocks.append(block)

    blocks.sort(key=lambda b: (b.header_row, b.start_col))
    return blocks


def extract_long_table(
    ws: Worksheet, blocks: List[Block], threshold: float
) -> pd.DataFrame:
    """
    Flatten all enzyme blocks into one long-format table

    Acceptor and donor labels follow ACCEPTOR_SUBSTRATES and DONOR_SUBSTRATES
    order. Skips diagonal-slash cells and empty numeric cells

    Args:
        ws: Activity worksheet
        blocks: Validated enzyme blocks
        threshold: Percent conversion at or above which Activity is 1

    Returns:
        pd.DataFrame: One row per tested enzyme/donor/acceptor cell
    """

    records = []
    for block in blocks:
        for row_offset, acceptor in enumerate(ACCEPTOR_NAMES):
            rr = block.data_start_row + row_offset
            for col_offset, donor in enumerate(DONOR_NAMES):
                cc = block.start_col + col_offset
                cell = ws.cell(row=rr, column=cc)
                if cell_has_diagonal_slash(cell):
                    continue
                val = to_float(cell.value)
                if val is None:
                    continue
                records.append(
                    {
                        "Enzyme": block.enzyme,
                        "GeneID": block.gene_id,
                        "DonorSub": donor,
                        "AcceptorSub": acceptor,
                        "PercentConversion": val,
                        "Activity": int(val >= threshold),
                        "ThresholdPercent": threshold,
                        "SourceSheet": ws.title,
                        "ExcelRow": rr,
                        "ExcelColumn": cc,
                    }
                )
    return pd.DataFrame.from_records(records)


def drop_enzymes_without_active_hits(
    df: pd.DataFrame, threshold: float
) -> pd.DataFrame:
    """
    Remove enzymes with no tested conversion at or above the threshold

    Args:
        df: Long-format activity table
        threshold: Minimum percent conversion counted as active

    Returns:
        pd.DataFrame: Rows for enzymes with at least one hit >= threshold
    """

    active_genes = df.groupby("GeneID")["PercentConversion"].max() >= threshold
    keep = active_genes[active_genes].index
    return df[df["GeneID"].isin(keep)].copy()


def load_sequence_map(path: Path, sheet: str = "Data S1") -> pd.DataFrame:
    """
    Load GeneID to protein sequence mapping from excel file

    Args:
        path: Workbook path
        sheet: Worksheet name

    Returns:
        pd.DataFrame: Columns GeneID, SEQ
    """

    df = pd.read_excel(path, sheet_name=sheet, engine="openpyxl")
    gene_col = "Accession number"
    seq_col = "AT peptide sequence"
    out = df[[gene_col, seq_col]].copy()
    out.columns = ["GeneID", "SEQ"]
    out["GeneID"] = out["GeneID"].map(
        lambda x: extract_gene_id(str(x)) if pd.notna(x) else ""
    )
    out["SEQ"] = out["SEQ"].map(norm_str)
    return out.dropna(subset=["GeneID", "SEQ"]).drop_duplicates("GeneID")


def add_sequence_and_smiles(
    long_df: pd.DataFrame, sequence_map: pd.DataFrame
) -> pd.DataFrame:
    """
    Attach sequences and donor.acceptor SMILES composite substrates

    Args:
        long_df: Long activity table
        sequence_map: GeneID to SEQ mapping

    Returns:
        pd.DataFrame: Enriched rows with SEQ and substrate SMILES columns
    """

    sequence_map["SEQ"] = sequence_map["SEQ"].str.replace("*", "")

    out = long_df.merge(sequence_map, on="GeneID", how="left")
    donor_smi = out["DonorSub"].map(DONOR_SUBSTRATES)
    acceptor_smi = out["AcceptorSub"].map(ACCEPTOR_SUBSTRATES)
    out["DonorForSubstrates"] = donor_smi
    out["AcceptorForSubstrates"] = acceptor_smi
    out["CompositeSubstrates"] = donor_smi.astype(str) + "." + acceptor_smi.astype(str)
    out["AcceptorSubstrates"] = acceptor_smi
    return out


def write_outputs(df: pd.DataFrame, outdir: Path) -> None:
    """
    Write em

    Args:
        df: Enriched long table.
        outdir: Output directory.
    """

    outdir.mkdir(parents=True, exist_ok=True)
    donor_dir = outdir / "koper_at_donor_specific"
    donor_dir.mkdir(parents=True, exist_ok=True)

    model_df = drop_rows_without_seq(df, "SEQ")

    all_binary = model_df.rename(columns={"CompositeSubstrates": "SUBSTRATES"})[
        ["SEQ", "SUBSTRATES", "Activity"]
    ]
    all_binary.to_csv(outdir / "koper_at_all_binary.csv", index=False)

    for donor, subdf in model_df.groupby("DonorSub", dropna=False):
        name = safe_filename(str(donor))
        donor_binary = subdf.rename(columns={"AcceptorSubstrates": "SUBSTRATES"})[
            ["SEQ", "SUBSTRATES", "Activity"]
        ]
        donor_binary.to_csv(
            donor_dir / f"koper_at_{name}_binary.csv", index=False
        )


def parse_args() -> argparse.Namespace:

    p = argparse.ArgumentParser(
        description="Reformat Koper et al. aminotransferase Supplementary Data 3."
    )
    p.add_argument("--input", type=Path, required=True, help="Input XLSX (MOESM4).")
    p.add_argument(
        "--sheet", default=None, help="Activity sheet name. Default: Data S3."
    )
    p.add_argument("--outdir", type=Path, required=True, help="Output directory.")
    p.add_argument(
        "--threshold",
        type=float,
        default=1.2,
        help="Active if percent conversion >= threshold. Default: 1.2",
    )
    p.add_argument(
        "--sequence-map",
        type=Path,
        default=None,
        help="XLSX with sequences (default: --input, sheet Data S1).",
    )
    p.add_argument(
        "--sequence-sheet", default="Data S1", help="Sequence worksheet name."
    )
    p.add_argument(
        "--keep-inactive-enzymes",
        action="store_true",
        help="Keep enzymes with no conversion >= threshold (default: drop them).",
    )
    p.add_argument(
        "--list-sheets", action="store_true", help="List worksheet names and exit."
    )
    return p.parse_args()


def main() -> None:

    args = parse_args()
    if not args.input.exists():
        raise FileNotFoundError(args.input)

    wb = load_workbook(args.input, data_only=True)
    if args.list_sheets:
        print("\n".join(wb.sheetnames))
        return

    sheet_name = args.sheet or "Data S3"
    if sheet_name not in wb.sheetnames:
        raise ValueError(f"Sheet {sheet_name!r} not found. Available: {wb.sheetnames}")
    ws = wb[sheet_name]

    seq_path = args.sequence_map or args.input
    seq_map = load_sequence_map(seq_path, sheet=args.sequence_sheet)

    blocks = detect_blocks(ws)
    if not blocks:
        raise RuntimeError("No enzyme blocks detected on the activity sheet.")

    args.outdir.mkdir(parents=True, exist_ok=True)

    long_df = extract_long_table(ws, blocks, threshold=args.threshold)
    if long_df.empty:
        raise RuntimeError(
            "Blocks were detected, but no numeric activity cells were extracted."
        )

    n_before = long_df["GeneID"].nunique()
    if not args.keep_inactive_enzymes:
        long_df = drop_enzymes_without_active_hits(long_df, args.threshold)
        n_dropped = n_before - long_df["GeneID"].nunique()
        if n_dropped:
            print(
                f"Dropped {n_dropped} enzymes with no conversion >= {args.threshold}%."
            )

    enriched = add_sequence_and_smiles(long_df, seq_map)
    write_outputs(enriched, args.outdir)

    print(
        f"Detected {len(blocks)} enzyme blocks ({EXPECTED_N_ROWS}x{EXPECTED_N_COLS} each)"
    )
    print(
        f"Extracted {len(enriched)} enzyme/donor/acceptor rows ({enriched['GeneID'].nunique()} enzymes)"
    )
    print(f"Activity threshold: >= {args.threshold}% conversion")
    print("Activity counts:")
    print(enriched["Activity"].value_counts().sort_index().to_string())
    print(f"Wrote outputs to: {args.outdir}")


if __name__ == "__main__":
    main()
