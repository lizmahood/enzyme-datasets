import argparse
import os
import re
from typing import Dict, List, Optional, Tuple

import pandas as pd
from pathlib import Path
import requests
import sys

from file_utils import drop_rows_without_seq

from download_utils import download_seqs

"""
Reformat CATNIP/aKG NHI enzyme screen data.

Paper:
    CATNIP -- alpha-ketoglutarate-dependent non-heme iron enzyme screen
    URL: https://www.nature.com/articles/s41586-025-09519-5

Expected input files, currently housed in data/raw/catnip/:
    SI_EnzymeTable_10012024.xlsx
    SI_SubstrateTable_10242024.xlsx
    SI_ReactionTable_10012024.xlsx
    ~~!! NOTE !!~~ In the reaction table, there are 4 sheets you can "unhide"
    to show the hidden reaction sheets. Right click on the "Reaction Table" sheet
    name and click "unhide"

Output files:
    (default)
    data/processed/catnip_screen_binary.csv
        SEQ,SUBSTRATES,Activity

    (optional)
    data/processed/catnip_screen_binary_metadata.csv
        Same as above plus enzyme/substrate IDs, accessions, names, train/test flags

Where do the labels come from?
    Enzymes = all Enzyme IDs in SI_EnzymeTable 
    Substrates = all substrates in SI_SubstrateTable with "Screened Substrate?" == T
    Positive = enz/sub pair appears in SI_ReactionTable with "Observed == T"
               OR score > 0 in a Reaction Sheet and "Literature" left blank
    Screen = enzymes with >=1 Reaction-Table Observed (not Literature). With
             --expand-enzyme-screen, also keep enzymes that have >=1 matrix cell > 0
             on any substrate even if Reaction Table lacks that screened hit.
             ~~!! Also NOTE !!~~ The default was NOT to expand the screen, I think this 
             corresponds more to what the authors did in the original paper. 
    Negative = screened enzyme, pair has all matrix-sheet cells blank, Visible by Mz,
               Expressed? == T, and not Positive

This should include only the experimentally observed/screened reactions.
It excludes literature-only reactions.
"""

RXN_SHEETS = ["Oxidation", "Desaturation", "Demethylation", "Rearrangement"]
FINAL_COLS = ["SEQ", "SUBSTRATES", "Activity"]


def truthy(x) -> bool:
    """
    Parse the T/blank convention used in the CATNIP supplement

    Args:
        x (any): The value to check

    Returns:
        bool: True if the value is T/TRUE/1/YES/Y, False otherwise
    """

    if pd.isna(x):
        return False

    if isinstance(x, bool):
        return x

    return str(x).strip().lower() in {"t", "true", "1", "yes", "y", "x"}


def clean_id(x, width: int = 3) -> Optional[str]:
    """
    Convert IDs like 2, '002', 'Sub 1', or 'Enzyme 1' to integers

    Args:
        x (any): The value to clean

    Returns:
        Optional[str]: The cleaned ID, or None if the value is not a valid ID
    """

    if pd.isna(x):
        return None

    if x == "nan":
        return None

    s = str(x).strip()
    if not s:
        return None

    s = re.sub(r"\.0$", "", s)
    if re.fullmatch(r"\d+", s):
        return s.zfill(width)

    return s


def coerce_matrix_score(x) -> Optional[float]:
    """
    String to float coercion, none on failure

    Args:
        x (any): The value to coerce

    Returns:
        Optional[float]: The coerced float, or None
    """

    if pd.isna(x):
        return None

    s = str(x).strip()
    if not s:
        return None
    try:
        return float(s)
    except ValueError:
        return None


def is_integer_like(x) -> bool:
    """
    Check if a value is integer-like

    Args:
        x (any): The value to check

    Returns:
        bool: True if the value is integer-like, False otherwise
    """

    if pd.isna(x):
        return False
    s = re.sub(r"\.0$", "", str(x).strip())
    return bool(re.fullmatch(r"\d+", s))


def import_enzyme_table(enzyme_file: str) -> pd.DataFrame:
    """
    Read in catnip enzyme table, do stuff

    Args:
        enzyme_file (str): The path to the enzyme table file

    Returns:
        pd.DataFrame: The enzyme table as a df
    """

    df = pd.read_excel(enzyme_file, sheet_name="Enzyme Table", engine="openpyxl")
    df = df.copy()

    df["accession_id"] = df["Accession ID"].map(
        lambda x: None if pd.isna(x) else str(x).strip()
    )
    df["accession_id"] = df["accession_id"].replace(
        {"nan": None, "": None, "None": None}
    )

    df["enzyme_id"] = df["Enzyme ID"].map(lambda x: clean_id(x, width=3))
    df["enzyme_id"] = df["enzyme_id"].astype(int)
    df = df.dropna(subset=["enzyme_id", "accession_id"])

    df["expressed"] = df["Expressed?"].map(truthy)

    return df


def import_substrates(substrate_file: str) -> pd.DataFrame:
    """
    Some lovely substrate formatting down here
    Only include substrates that were screened and detected by mass spec

    Args:
        substrate_file (str): The path to the substrate table file

    Returns:
        pd.DataFrame: The substrate table as a df
    """

    df = pd.read_excel(substrate_file, sheet_name="Summary", engine="openpyxl")

    df = df.copy()
    df["substrate_id"] = df["Substrate ID"].map(clean_id)
    df = df.dropna(subset=["substrate_id", "SMILES"])
    df["substrate_id"] = df["substrate_id"].astype(int)

    df["screened"] = df["Screened Substrate?"].map(truthy)
    df["visible"] = df["Visible by Mz"].map(truthy)

    return df


def import_reaction_table(reaction_file: str) -> pd.DataFrame:
    """
    Filter reaction table to exclude any reaction that's literature only

    Args:
        reaction_file (str): The path to the reaction table file

    Returns:
        pd.DataFrame: The reaction table as a df
    """

    df = pd.read_excel(reaction_file, sheet_name="Reaction Table", engine="openpyxl")

    out = df.copy()
    out["substrate_id"] = df["Substrate"].map(clean_id)
    out["enzyme_id"] = df["Enzyme"].map(clean_id)
    out = out.dropna(subset=["substrate_id", "enzyme_id"])
    out["substrate_id"] = out["substrate_id"].astype(int)
    out["enzyme_id"] = out["enzyme_id"].astype(int)

    out["observed"] = df["Observed"].map(truthy)
    out["literature"] = df["Literature"].map(truthy)
    out["reaction_type"] = df["Reaction Type"].map(
        lambda x: str(x).strip() if pd.notna(x) else None
    )

    ## Collapse duplicate enzyme-substrate rows but preserve reaction-type info
    grouped = (
        out.groupby(["enzyme_id", "substrate_id"], dropna=False)
        .agg(
            **{
                "rxn_observed": ("observed", "any"),
                "rxn_literature": ("literature", "any"),
                "rxn_train": ("Train", "any"),
                "rxn_test": ("Test", "any"),
                "rxn_types": (
                    "reaction_type",
                    lambda s: ";".join(
                        sorted({str(x) for x in s.dropna() if str(x).strip()})
                    ),
                ),
            }
        )
        .reset_index()
    )
    return grouped


def import_hidden_matrix_scores(path: Path) -> pd.DataFrame:
    """
    Return one row per enzyme-substrate pair with available numeric matrix scores.
    Blanks/non-numeric cells are not allowed and remain NaN after merging.

    Args:
        path (Path): The path to the reaction table file

    Returns:
        pd.DataFrame: The reaction table as a df
    """
    frames: List[pd.DataFrame] = []

    for sheet in RXN_SHEETS:
        try:
            raw = pd.read_excel(path, sheet_name=sheet, dtype=object, header=None)
        except ValueError:
            print(f"Warning: hidden matrix sheet not found: {sheet}", file=sys.stderr)
            continue

        header = raw.iloc[0].tolist()
        data = raw.iloc[1:].copy()

        ncols = len(header)
        enzyme_col_idx = 0

        col_pairs: List[Tuple[int, int]] = []
        for col_idx in range(2, max(2, ncols - 2)):
            sid_s = clean_id(header[col_idx], 3)
            if sid_s is None or not re.fullmatch(r"\d{3}", sid_s):
                continue
            col_pairs.append((col_idx, int(sid_s)))

        rows = []
        for _, row in data.iterrows():
            eid_s = clean_id(row.iloc[enzyme_col_idx], 3)
            if eid_s is None or not re.fullmatch(r"\d{3}", eid_s):
                continue
            eid_i = int(eid_s)
            for col_idx, sid_i in col_pairs:
                score = coerce_matrix_score(row.iloc[col_idx])
                if score is None:
                    continue
                rows.append(
                    {"enzyme_id": eid_i, "substrate_id": sid_i, f"{sheet} score": score}
                )

        if rows:
            frame = pd.DataFrame(rows)
            ## In case duplicate cells arise, keep max score.
            frame = frame.groupby(["enzyme_id", "substrate_id"], as_index=False)[
                f"{sheet} score"
            ].max()
            frames.append(frame)

    if not frames:
        cols = ["enzyme_id", "substrate_id"] + [f"{s} score" for s in RXN_SHEETS]
        return pd.DataFrame(columns=cols)

    merged = frames[0]
    for frame in frames[1:]:
        merged = merged.merge(frame, on=["enzyme_id", "substrate_id"], how="outer")

    return merged


def make_screen_grid(
    enzyme_df: pd.DataFrame, substrate_df: pd.DataFrame
) -> pd.DataFrame:
    """
    Make a grid of all tested enzyme-substrate pairs

    Args:
        enzyme_df (pd.DataFrame): The enzyme table
        substrate_df (pd.DataFrame): The substrate table

    Returns:
        pd.DataFrame: The grid of enzyme-substrate pairs
    """

    enz_cols = ["enzyme_id", "accession_id", "SEQ", "expressed"]
    sub_cols = ["substrate_id", "SMILES", "screened", "visible"]

    enzymes = enzyme_df[enz_cols].drop_duplicates("enzyme_id").copy()
    substrates = (
        substrate_df[substrate_df["screened"]][sub_cols]
        .drop_duplicates("substrate_id")
        .copy()
    )

    enzymes["_key"] = 1
    substrates["_key"] = 1
    grid = enzymes.merge(substrates, on="_key", how="outer").drop(columns="_key")
    return grid


def assign_labels(
    grid: pd.DataFrame,
    matrix_scores: pd.DataFrame,
    observed_pairs: pd.DataFrame,
    expand_enzyme_screen: bool = False,
) -> pd.DataFrame:
    """
    Assign labels to the enzyme-substrate pairs

    Args:
        grid (pd.DataFrame): The grid of enzyme-substrate pairs
        matrix_scores (pd.DataFrame): The matrix scores
        observed_pairs (pd.DataFrame): The observed pairs
        expand_enzyme_screen: If True, also keep enzymes that have matrix > 0 for any pair.

    Returns:
        pd.DataFrame: The labelled dataframe
    """

    out = grid.merge(matrix_scores, on=["enzyme_id", "substrate_id"], how="left")
    out = out.merge(observed_pairs, on=["enzyme_id", "substrate_id"], how="left")

    out["rxn_observed"] = out["rxn_observed"].fillna(False).astype(bool)
    out["rxn_literature"] = out["rxn_literature"].fillna(False).astype(bool)
    out["rxn_train"] = out["rxn_train"].fillna(False).astype(bool)
    out["rxn_test"] = out["rxn_test"].fillna(False).astype(bool)
    out["rxn_types"] = out["rxn_types"].fillna("")

    score_cols = [c for c in out.columns if c.endswith(" score")]

    screen_obs_pre = out["rxn_observed"] & ~out["rxn_literature"]
    keep_obs = screen_obs_pre.groupby(out["enzyme_id"]).transform("any")
    if expand_enzyme_screen:
        if score_cols:
            matrix_hit = (
                (out[score_cols].fillna(0) > 0)
                .any(axis=1)
                .groupby(out["enzyme_id"])
                .transform("any")
            )
        else:
            matrix_hit = pd.Series(False, index=out.index)
        keep_enzyme = keep_obs | matrix_hit
    else:
        keep_enzyme = keep_obs
    out = out.loc[keep_enzyme].copy()

    if score_cols:
        scores = out[score_cols]
        out["matrix_available"] = scores.notna().any(axis=1)
        out["matrix_positive"] = (scores.fillna(0) > 0).any(axis=1)
    else:
        out["matrix_available"] = False
        out["matrix_positive"] = False

    screen_observed = out["rxn_observed"] & ~out["rxn_literature"]
    positive = out["matrix_positive"] | screen_observed

    negative_candidate = (
        ~out["matrix_available"]
        & out["visible"].astype(bool)
        & out["expressed"].astype(bool)
        & ~positive
    )

    out["label"] = "unknown"
    out.loc[positive, "label"] = "positive"
    out.loc[negative_candidate, "label"] = "negative_candidate"

    out["activity"] = pd.NA
    out.loc[positive, "activity"] = 1
    out.loc[negative_candidate, "activity"] = 0

    return out


def write_outputs(
    labelled: pd.DataFrame, outdir: str, basename: str, write_unknowns: bool
) -> None:
    """
    Write the outputs to the given directory

    Args:
        labelled (pd.DataFrame): The labelled dataframe
        outdir (str): The output directory
        basename (str): The basename of the output files
        write_unknowns (bool): Whether to write the unknowns
    """

    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    included = labelled[
        labelled["label"].isin(["positive", "negative_candidate"])
    ].copy()
    included = included[included["activity"].notna()].copy()
    included["activity"] = included["activity"].astype(int)

    # Main output cannot include rows without sequence or substrate SMILES.
    final = included[included["SMILES"].notna()].copy()
    final = drop_rows_without_seq(final, "SEQ")
    final = final[final["SMILES"].astype(str).str.strip().ne("")].copy()
    final_out = final.rename(columns={"SMILES": "SUBSTRATES", "activity": "Activity"})[
        FINAL_COLS
    ]

    final_path = outdir / f"{basename}.csv"
    metadata_path = outdir / f"{basename}_metadata.csv"

    final_out.to_csv(final_path, index=False)
    final.to_csv(metadata_path, index=False)

    print(f"Wrote {final_path} with shape {final_out.shape}")
    print(f"Wrote {metadata_path} with shape {final.shape}")
    print("Included label counts:")
    print(included["label"].value_counts().to_string())
    print("Activity counts in final SEQ/SUBSTRATES output:")
    print(final_out["Activity"].value_counts(dropna=False).sort_index().to_string())
    print(f"Unique enzymes (final output): {final['enzyme_id'].nunique()}")
    print(f"Unique substrates (final output): {final['substrate_id'].nunique()}")

    if write_unknowns:
        unknown = labelled[labelled["label"].eq("unknown")].copy()
        unknown_path = outdir / f"{basename}_unknowns.csv"
        unknown.to_csv(unknown_path, index=False)
        print(f"Wrote {unknown_path} with shape {unknown.shape}")


def argparser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--outdir", type=str, default="data/processed")
    parser.add_argument("--rawdir", type=str, default="data/raw/catnip")
    parser.add_argument(
        "--enzyme-file",
        type=str,
        default="data/raw/catnip/SI_EnzymeTable_10012024.xlsx",
    )
    parser.add_argument(
        "--substrate-file",
        type=str,
        default="data/raw/catnip/SI_SubstrateTable_10242024.xlsx",
    )
    parser.add_argument(
        "--reaction-file",
        type=str,
        default="data/raw/catnip/SI_ReactionTable_10012024.xlsx",
    )
    parser.add_argument(
        "--expand-enzyme-screen",
        action="store_true",
        help=(
            "Also include enzymes that have matrix > 0 for some substrate, "
            "even without a Reaction Table Observed+ (not Literature) row."
        ),
    )
    args = parser.parse_args()

    return args


def main(
    outdir: str,
    rawdir: str,
    enzyme_file: str,
    substrate_file: str,
    reaction_file: str,
    expand_enzyme_screen: bool = False,
) -> None:
    os.makedirs(outdir, exist_ok=True)

    enzymes = import_enzyme_table(enzyme_file)
    substrates = import_substrates(substrate_file)

    accessions = (
        enzymes["accession_id"].dropna().astype(str).str.strip().unique().tolist()
    )
    id_to_seq = download_seqs(accessions)

    missing_seq = sorted(set(accessions).difference(id_to_seq))

    if missing_seq:
        print(
            f"WARNING: dropping {len(missing_seq)} enzymes without resolved sequences."
        )
        print("First missing accessions:", missing_seq[:20])

    enzymes = enzymes[enzymes["accession_id"].isin(id_to_seq)].copy()
    enzymes["SEQ"] = enzymes["accession_id"].map(id_to_seq)

    grid = make_screen_grid(enzymes, substrates)
    matrix_scores = import_hidden_matrix_scores(Path(reaction_file))
    observed_pairs = import_reaction_table(Path(reaction_file))
    labelled = assign_labels(
        grid,
        matrix_scores,
        observed_pairs,
        expand_enzyme_screen=expand_enzyme_screen,
    )
    write_outputs(labelled, outdir, "catnip_screen_binary", write_unknowns=False)


if __name__ == "__main__":
    args = argparser()
    main(
        outdir=args.outdir,
        rawdir=args.rawdir,
        enzyme_file=args.enzyme_file,
        substrate_file=args.substrate_file,
        reaction_file=args.reaction_file,
        expand_enzyme_screen=args.expand_enzyme_screen,
    )
