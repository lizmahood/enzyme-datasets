#!/usr/bin/env python3
"""
Extract the color-coded nitrilase activity matrix from Figure S1 of:

  data/raw/vergne_nitrilase/adsc_201201098_sm_miscellaneous_information.pdf

The script:
    1. Reads Figure S1 pages from the PDF.
    2. Uses PDF text extraction to recover nitrilase IDs and UniProt IDs.
    3. Samples a regular grid over the color-coded activity cells (crop from --crop or auto-detect).
    4. Classifies each enzyme/substrate cell by color (0 / 1 / 2).
    5. Maps substrate column indices 1..25 to SMILES via SUBSTRATES.
    6. Writes audit PNGs/CSVs and a final SEQ,SUBSTRATES,Activity CSV.

Crop coordinates are pixel coordinates in the rendered PNG at the chosen --zoom (default 6).

Usage (in repo root): 
    python bin/reformat_vergne_nitrilase.py \
        --pdf ./data/raw/vergne_nitrilase/adsc_201201098_sm_miscellaneous_information.pdf \
        --outdir ./data/processed/ \
        --intermediate-dir ./data/raw/vergne_nitrilase \
        --crop 3:2436,616,4526,2820 \
        --crop 4:2436,426,4526,2943 \
        --crop 5:2432,426,4522,1492
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))
from download_utils import download_seqs
from file_utils import drop_rows_without_seq

import fitz  # PyMuPDF
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

FIGURE_PAGES_1BASED = [3, 4, 5]

## Substrate column index (1-25), values are nitrile SMILES
SUBSTRATES: Dict[str, str] = {
    "1": "CCCCC#N",
    "2": "C(CC#N)CC#N",
    "3": "C1=CC=C(C=C1)CCC#N",
    "4": "CC(C)C#N",
    "5": "CC#N",
    "6": "C1=CC=C(C=C1)C#N",
    "7": "C1=CC(=CC=C1C#N)C#N",
    "8": "C1=CC=NC(=C1)C#N",
    "9": "CC/C=C/C#N",
    "10": "C(=C/C#N)\\C#N",
    "11": "C1=CC=C(C=C1)/C=C/C#N",
    "12": "C1=CC=C(C=C1)CC#N",
    "13": "CC(C)CC1=CC=C(C=C1)C(C)C#N",
    "14": "C1=CC=C2C(=C1)C(=CN2)CC#N",
    "15": "C1=CSC(=C1)CC#N",
    "16": "C1=CC=C(C=C1)/C=C(/C#N)\\C2=CC=CC=C2",
    "17": "C(C#N)O",
    "18": "C1=CC=C(C=C1)C(C#N)O",
    "19": "CCCC(C#N)O",
    "20": "C(CO)C#N",
    "21": "CCC(CC#N)O",
    "22": "C1=CC=C(C=C1)C(CC#N)O",
    "23": "C(CN)C#N",
    "24": "CCC(CC#N)N",
    "25": "C1=CC=C(C=C1)C(CC#N)N",
}

SUBSTRATE_IDS: List[str] = list(SUBSTRATES.keys())
N_SUBSTRATES = len(SUBSTRATES)

if SUBSTRATE_IDS != [str(i) for i in range(1, N_SUBSTRATES + 1)]:
    raise ValueError(
        f"SUBSTRATES keys must be '1'..'{N_SUBSTRATES}' in order; got {SUBSTRATE_IDS[:5]}...{SUBSTRATE_IDS[-3:]}"
    )

FINAL_COLS = ["SEQ", "SUBSTRATES", "Activity"]

UNIPROT_RE = re.compile(
    r"^[A-NR-Z][0-9][A-Z0-9]{3}[0-9]$|^[OPQ][0-9][A-Z0-9]{3}[0-9]$",
    re.I,
)
NIT_RE = re.compile(r"^NIT\d+$", re.I)


@dataclass
class CropBox:
    """Pixel bounding box of the activity grid on a rendered page."""

    x0: int
    y0: int
    x1: int
    y1: int


@dataclass
class PageExtraction:
    """Parsed activity matrix and metadata for one PDF page."""

    page_num_1based: int
    enzyme_rows: pd.DataFrame
    substrate_ids: List[str]
    crop: CropBox
    cell_records: List[dict]


def normalize_space(s: str) -> str:
    """
    Collapse whitespace and strip a string.

    Args:
        s: Input string.

    Returns:
        str: Normalized string.
    """

    return re.sub(r"\s+", " ", s).strip()


def normalize_substrate_id(substrate_id) -> str:
    """
    Normalize a substrate column label to a SUBSTRATES dict key.

    Args:
        substrate_id: Raw substrate index from PDF or CSV.

    Returns:
        str: Key such as '1'..'25'.
    """

    s = normalize_space(str(substrate_id))
    if s.isdigit():
        return str(int(s))
    return s


def map_substrate_smiles(substrate_id) -> Optional[str]:
    """
    Look up SMILES for a substrate column index.

    Args:
        substrate_id: Substrate index (typically 1..25).

    Returns:
        Optional[str]: SMILES string, or None if not in SUBSTRATES.
    """

    return SUBSTRATES.get(normalize_substrate_id(substrate_id))


def ensure_dir(path: Path) -> None:
    """
    Create a directory if it does not exist.

    Args:
        path: Directory path.
    """

    path.mkdir(parents=True, exist_ok=True)


def render_page(doc: fitz.Document, page_num_1based: int, zoom: float) -> Image.Image:
    """
    Rasterize one PDF page to an RGB image.

    Args:
        doc: Open PyMuPDF document.
        page_num_1based: 1-based page number.
        zoom: Scale factor for rendering.

    Returns:
        Image.Image: Rendered page.
    """

    page = doc[page_num_1based - 1]
    pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), alpha=False)
    return Image.frombytes("RGB", (pix.width, pix.height), pix.samples)


def get_page_words(doc: fitz.Document, page_num_1based: int) -> pd.DataFrame:
    """
    Return word-level text with PDF bounding boxes.

    Args:
        doc: Open PyMuPDF document.
        page_num_1based: 1-based page number.

    Returns:
        pd.DataFrame: One row per word with coordinates and text.
    """

    page = doc[page_num_1based - 1]
    rows = []
    for w in page.get_text("words"):
        x0, y0, x1, y1, text, block, line, word = w[:8]
        rows.append(
            {
                "x0": x0,
                "y0": y0,
                "x1": x1,
                "y1": y1,
                "text": text,
                "block": block,
                "line": line,
                "word": word,
            }
        )
    return pd.DataFrame(rows)


def pick_uniprot_for_nit_row(band: pd.DataFrame, nit_y_center: float) -> str:
    """
    Choose the UniProt accession on the same table row as the NIT### token.

    PDF rows are spaced ~6 pt apart while a wide y-band can include the previous
    row's accession (leftmost in x). Prefer the accession whose vertical center
    is closest to the NIT token.

    Args:
        band: Words to the right of the NIT id within a vertical search band.
        nit_y_center: Vertical center of the NIT token (PDF points).

    Returns:
        str: UniProt accession, or empty string if none found.
    """

    best: Optional[Tuple[float, str]] = None
    for _, w in band.iterrows():
        t = str(w["text"]).strip()
        if not UNIPROT_RE.match(t):
            continue
        dy = abs(float(w["_y_center"]) - nit_y_center)
        if best is None or dy < best[0]:
            best = (dy, t.upper())
    return best[1] if best else ""

def extract_enzyme_rows_from_words(
    words: pd.DataFrame, y_tol: float = 5.0
) -> pd.DataFrame:
    """
    Extract table rows from NIT### tokens and nearby UniProt accessions.

    UniProt IDs often sit on the same visual row but a different PDF text line
    than the nitrilase ID.

    Args:
        words: Word-level page text.
        y_tol: Vertical half-width (PDF points) when collecting candidate words.

    Returns:
        pd.DataFrame: Columns Nitrilase ID, UniProt ID, row_y_pdf, line_text.
    """

    if words.empty:
        return pd.DataFrame(
            columns=["Nitrilase ID", "UniProt ID", "row_y_pdf", "line_text"]
        )

    nit_hits = words[words["text"].astype(str).str.match(NIT_RE, na=False)].copy()
    if nit_hits.empty:
        return pd.DataFrame(
            columns=["Nitrilase ID", "UniProt ID", "row_y_pdf", "line_text"]
        )

    y_centers = (words["y0"].astype(float) + words["y1"].astype(float)) / 2
    words = words.assign(_y_center=y_centers)
    nit_hits = nit_hits.assign(
        _y_center=(nit_hits["y0"].astype(float) + nit_hits["y1"].astype(float)) / 2
    )

    out = []
    for _, nit_row in nit_hits.sort_values(["y0", "x0"]).iterrows():
        nit_id = str(nit_row["text"]).strip().upper()
        row_y = float(nit_row["y0"])
        nit_y_center = float(nit_row["_y_center"])
        nit_x1 = float(nit_row["x1"])

        band = words[
            (words["_y_center"] >= nit_y_center - y_tol)
            & (words["_y_center"] <= nit_y_center + y_tol)
            & (words["x0"].astype(float) > nit_x1 - 2)
        ].sort_values("x0")

        texts = [str(t).strip() for t in band["text"].tolist()]
        uniprot_id = pick_uniprot_for_nit_row(band, nit_y_center)

        if not uniprot_id and nit_id == "NIT161":
            uniprot_id = ""

        out.append(
            {
                "Nitrilase ID": nit_id,
                "UniProt ID": uniprot_id,
                "row_y_pdf": row_y,
                "line_text": normalize_space(" ".join(texts)),
            }
        )

    df = pd.DataFrame(out)
    if not df.empty:
        df = (
            df.drop_duplicates(subset=["Nitrilase ID"])
            .sort_values("row_y_pdf")
            .reset_index(drop=True)
        )
    return df


def substrates_reference_table() -> pd.DataFrame:
    """
    Build a reference table of substrate indices and SMILES.

    Returns:
        pd.DataFrame: Columns Substrate ID, SMILES.
    """

    return pd.DataFrame(
        {
            "Substrate ID": SUBSTRATE_IDS,
            "SMILES": [SUBSTRATES[k] for k in SUBSTRATE_IDS],
        }
    )


def parse_crop_args(crop_args: Optional[List[str]]) -> Dict[int, CropBox]:
    """
    Parse --crop PAGE:x0,y0,x1,y1 arguments.

    Args:
        crop_args: List of crop specification strings.

    Returns:
        Dict[int, CropBox]: Page number to crop box.
    """

    out: Dict[int, CropBox] = {}
    if not crop_args:
        return out
    for item in crop_args:
        m = re.match(r"^(\d+):(\d+),(\d+),(\d+),(\d+)$", item.strip())
        if not m:
            raise ValueError(f"Bad --crop format: {item}")
        page = int(m.group(1))
        x0, y0, x1, y1 = map(int, m.groups()[1:])
        out[page] = CropBox(x0, y0, x1, y1)
    return out


def group_consecutive(vals: Sequence[int], max_gap: int = 1) -> List[List[int]]:
    """
    Group integers into runs separated by at most max_gap.

    Args:
        vals: Integer positions.
        max_gap: Maximum gap within a group.

    Returns:
        List[List[int]]: Consecutive groups.
    """

    if len(vals) == 0:
        return []
    vals = sorted(map(int, vals))
    groups = [[vals[0]]]
    for v in vals[1:]:
        if v - groups[-1][-1] <= max_gap:
            groups[-1].append(v)
        else:
            groups.append([v])
    return groups


def detect_grid_crop(img: Image.Image, page_num_1based: int) -> CropBox:
    """
    Estimate activity-cell grid crop using dark grid-line projections.

    Args:
        img: Rendered page image.
        page_num_1based: Page number (page 5 uses a shorter vertical crop).

    Returns:
        CropBox: Estimated activity grid in pixel coordinates.
    """

    arr = np.array(img)
    h, w = arr.shape[:2]
    gray = arr.mean(axis=2)
    dark = gray < 110

    y_min_search = int(h * 0.04)
    y_max_search = int(h * 0.92)
    x_min_search = int(w * 0.02)
    x_max_search = int(w * 0.98)

    sub = dark[y_min_search:y_max_search, x_min_search:x_max_search]
    y_proj = sub.sum(axis=1)
    y_thresh = max(20, np.percentile(y_proj, 95) * 0.35)
    ys = np.where(y_proj > y_thresh)[0] + y_min_search

    if len(ys) == 0:
        return CropBox(int(w * 0.525), int(h * 0.10), int(w * 0.96), int(h * 0.70))

    y_groups = group_consecutive(ys, max_gap=12)
    y_group = max(y_groups, key=lambda g: len(g))
    table_y0 = max(0, min(y_group) - 8)
    table_y1 = min(h, max(y_group) + 8)

    table_dark = dark[table_y0:table_y1, x_min_search:x_max_search]
    x_proj = table_dark.sum(axis=0)
    x_thresh = max(10, np.percentile(x_proj, 95) * 0.25)
    xs = np.where(x_proj > x_thresh)[0] + x_min_search

    if len(xs) == 0:
        return CropBox(int(w * 0.525), table_y0, int(w * 0.96), table_y1)

    x_groups = group_consecutive(xs, max_gap=12)
    table_x0 = min(min(g) for g in x_groups)
    table_x1 = max(max(g) for g in x_groups)

    activity_x0 = max(int(w * 0.515), table_x0)
    activity_x1 = min(int(w * 0.955), table_x1)

    if page_num_1based == 5:
        activity_y1 = min(table_y1, int(h * 0.52))
    else:
        activity_y1 = table_y1

    return CropBox(activity_x0, table_y0, activity_x1, activity_y1)


def compute_cell_centers(
    crop: CropBox, n_rows: int, n_cols: int
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Place uniform grid cell centers inside a crop box.

    Args:
        crop: Activity grid bounds.
        n_rows: Number of enzyme rows.
        n_cols: Number of substrate columns.

    Returns:
        Tuple[np.ndarray, np.ndarray]: x_centers, y_centers.
    """

    xs = np.linspace(crop.x0, crop.x1, n_cols + 1)
    ys = np.linspace(crop.y0, crop.y1, n_rows + 1)
    x_centers = (xs[:-1] + xs[1:]) / 2
    y_centers = (ys[:-1] + ys[1:]) / 2
    return x_centers, y_centers


def median_patch_rgb(
    img: Image.Image, x: float, y: float, radius: int = 3
) -> Tuple[int, int, int]:
    """
    Median RGB over a square patch centered at (x, y).

    Args:
        img: Source image.
        x: Center x in pixels.
        y: Center y in pixels.
        radius: Half-width of the patch in pixels.

    Returns:
        Tuple[int, int, int]: Median R, G, B.
    """

    arr = np.array(img)
    h, w = arr.shape[:2]
    xi = int(round(x))
    yi = int(round(y))
    x0 = max(0, xi - radius)
    x1 = min(w, xi + radius + 1)
    y0 = max(0, yi - radius)
    y1 = min(h, yi + radius + 1)
    patch = arr[y0:y1, x0:x1, :]
    med = np.median(patch.reshape(-1, 3), axis=0)
    return tuple(int(round(v)) for v in med)


def classify_activity(rgb: Tuple[int, int, int]) -> Tuple[int, str]:
    """
    Classify sampled RGB into activity classes.

    2 = high activity (dark green), 1 = activity (light green), 0 = no activity.

    Args:
        rgb: Median cell color.

    Returns:
        Tuple[int, str]: ActivityClass and ActivityLabel.
    """

    r, g, b = rgb
    green_excess = g - max(r, b)

    if green_excess > 35 and g > 115:
        if r < 100 and g < 185:
            return 2, "high_activity"
        return 1, "activity"

    return 0, "no_activity"


def draw_overlay(
    img: Image.Image,
    crop: CropBox,
    x_centers: np.ndarray,
    y_centers: np.ndarray,
    out_path: Path,
    title: str,
) -> None:
    """
    Save an audit image with crop rectangle and cell centers.

    Args:
        img: Rendered page.
        crop: Activity grid bounds.
        x_centers: Column center x coordinates.
        y_centers: Row center y coordinates.
        out_path: Output PNG path.
        title: Label drawn on the image.
    """

    overlay = img.copy()
    draw = ImageDraw.Draw(overlay)

    draw.rectangle((crop.x0, crop.y0, crop.x1, crop.y1), outline=(255, 0, 0), width=4)

    n_cols = len(x_centers)
    n_rows = len(y_centers)
    x_edges = np.linspace(crop.x0, crop.x1, n_cols + 1)
    y_edges = np.linspace(crop.y0, crop.y1, n_rows + 1)

    for x in x_edges:
        draw.line((x, crop.y0, x, crop.y1), fill=(255, 0, 0), width=1)
    for y in y_edges:
        draw.line((crop.x0, y, crop.x1, y), fill=(255, 0, 0), width=1)

    for y in y_centers:
        for x in x_centers:
            rr = 4
            draw.ellipse((x - rr, y - rr, x + rr, y + rr), outline=(0, 0, 255), width=2)

    draw.text((20, 20), title, fill=(255, 0, 0))
    overlay.save(out_path)


def crop_and_save(img: Image.Image, crop: CropBox, out_path: Path) -> None:
    """
    Save a cropped PNG of the activity grid.

    Args:
        img: Rendered page.
        crop: Crop bounds.
        out_path: Output path.
    """

    img.crop((crop.x0, crop.y0, crop.x1, crop.y1)).save(out_path)


def extract_page(
    doc: fitz.Document,
    page_num_1based: int,
    zoom: float,
    explicit_crop: Optional[CropBox],
    outdir: Path,
    patch_radius: int,
    seen_nit_ids: Optional[set[str]] = None,
) -> PageExtraction:
    """
    Extract one Figure S1 page: enzymes, fixed substrate columns, and cell activities.

    Substrate columns always follow SUBSTRATE_IDS / SUBSTRATES order (1..25).

    Args:
        doc: Open PDF.
        page_num_1based: 1-based page index.
        zoom: Render scale.
        explicit_crop: User crop override, if any.
        outdir: Directory for PNG/CSV audit files.
        patch_radius: RGB sampling radius in pixels.
        seen_nit_ids: Nitrilase IDs already emitted on earlier pages (skipped).

    Returns:
        PageExtraction: Parsed page results.
    """

    img = render_page(doc, page_num_1based, zoom)
    img.save(outdir / "rendered_pages" / f"page_{page_num_1based}.png")

    words = get_page_words(doc, page_num_1based)
    enzyme_rows = extract_enzyme_rows_from_words(words)
    if seen_nit_ids:
        enzyme_rows = enzyme_rows[
            ~enzyme_rows["Nitrilase ID"].str.upper().isin(seen_nit_ids)
        ].reset_index(drop=True)

    substrate_ids = list(SUBSTRATE_IDS)
    crop = (
        explicit_crop
        if explicit_crop is not None
        else detect_grid_crop(img, page_num_1based)
    )

    if enzyme_rows.empty:
        raise RuntimeError(f"No NIT enzyme rows extracted from page {page_num_1based}")

    n_rows = len(enzyme_rows)
    n_cols = len(substrate_ids)
    x_centers, y_centers = compute_cell_centers(crop, n_rows, n_cols)

    cell_records = []
    for row_idx, (_, erow) in enumerate(enzyme_rows.iterrows()):
        for col_idx, substrate_id in enumerate(substrate_ids):
            x = float(x_centers[col_idx])
            y = float(y_centers[row_idx])
            rgb = median_patch_rgb(img, x, y, radius=patch_radius)
            activity, activity_label = classify_activity(rgb)
            cell_records.append(
                {
                    "page": page_num_1based,
                    "row_index_on_page": row_idx,
                    "col_index": col_idx,
                    "Nitrilase ID": erow["Nitrilase ID"],
                    "UniProt ID": erow["UniProt ID"],
                    "Substrate ID": substrate_id,
                    "Substrate SMILES": SUBSTRATES[substrate_id],
                    "x_px": x,
                    "y_px": y,
                    "R": rgb[0],
                    "G": rgb[1],
                    "B": rgb[2],
                    "ActivityClass": activity,
                    "ActivityLabel": activity_label,
                    "ActivityBinary": 1 if activity > 0 else 0,
                }
            )

    draw_overlay(
        img,
        crop,
        x_centers,
        y_centers,
        outdir / "overlays" / f"page_{page_num_1based}_overlay.png",
        title=f"Page {page_num_1based}: {n_rows} rows x {n_cols} columns",
    )
    crop_and_save(
        img, crop, outdir / "crops" / f"page_{page_num_1based}_activity_grid_crop.png"
    )
    pd.DataFrame(cell_records).to_csv(
        outdir / "cell_samples" / f"page_{page_num_1based}_cell_samples.csv",
        index=False,
    )

    return PageExtraction(
        page_num_1based=page_num_1based,
        enzyme_rows=enzyme_rows,
        substrate_ids=substrate_ids,
        crop=crop,
        cell_records=cell_records,
    )


def build_activity_matrix(
    long_df: pd.DataFrame, enzyme_df: pd.DataFrame
) -> pd.DataFrame:
    """
    Build a wide activity table: Nitrilase ID, UniProt ID, then classes per substrate.

    Args:
        long_df: Long-format cell records.
        enzyme_df: Enzyme metadata with UniProt IDs.

    Returns:
        pd.DataFrame: Wide matrix with substrate columns in SUBSTRATE_IDS order.
    """

    nit_order = long_df["Nitrilase ID"].drop_duplicates().tolist()
    activity = long_df.pivot_table(
        index="Nitrilase ID",
        columns="Substrate ID",
        values="ActivityClass",
        aggfunc="first",
    )
    activity = activity.reindex(index=nit_order, columns=SUBSTRATE_IDS)
    uniprot = enzyme_df.drop_duplicates("Nitrilase ID").set_index("Nitrilase ID")[
        "UniProt ID"
    ]
    matrix = activity.reset_index()
    matrix.insert(1, "UniProt ID", matrix["Nitrilase ID"].map(uniprot).fillna(""))
    return matrix


def build_seq_substrates_output(
    long_df: pd.DataFrame, id_to_seq: Dict[str, str]
) -> pd.DataFrame:
    """
    Build enzyme-datasets style rows: SEQ, SUBSTRATES (SMILES), Activity.

    Args:
        long_df: Long-format cell records.
        id_to_seq: UniProt accession to protein sequence.

    Returns:
        pd.DataFrame: Rows with FINAL_COLS; drops missing SEQ or SMILES.
    """

    sub_id = long_df["Substrate ID"].map(normalize_substrate_id)
    out = pd.DataFrame(
        {
            "SEQ": long_df["UniProt ID"].astype(str).str.strip().map(id_to_seq),
            "SUBSTRATES": sub_id.map(SUBSTRATES),
            "Activity": long_df["ActivityClass"].astype(int),
        }
    )
    out = drop_rows_without_seq(out, "SEQ")
    out = out[out["SUBSTRATES"].notna() & out["SUBSTRATES"].astype(str).str.strip().ne("")]
    return out[FINAL_COLS]


def write_detected_crops(outdir: Path, crops: Dict[int, CropBox]) -> None:
    """
    Write detected or user crop boxes as JSON for reuse.

    Args:
        outdir: Output directory.
        crops: Page number to crop box.
    """

    cfg = {
        str(page): {"x0": c.x0, "y0": c.y0, "x1": c.x1, "y1": c.y1}
        for page, c in crops.items()
    }
    (outdir / "detected_crops.json").write_text(json.dumps(cfg, indent=2))


def parse_args() -> argparse.Namespace:
    """
    Parse command-line arguments.

    Returns:
        argparse.Namespace: Parsed arguments.
    """

    parser = argparse.ArgumentParser(
        description="Extract color-coded nitrilase activity matrix from Figure S1 PDF pages."
    )
    parser.add_argument("--pdf", type=Path, required=True, help="Input PDF path.")
    parser.add_argument(
        "--outdir", type=Path, required=True, help="Output directory for final CSV."
    )
    parser.add_argument(
        "--zoom", type=float, default=6.0, help="Render zoom. Default: 6."
    )
    parser.add_argument(
        "--pages",
        nargs="+",
        type=int,
        default=FIGURE_PAGES_1BASED,
        help="1-based PDF pages. Default: 3 4 5.",
    )
    parser.add_argument(
        "--crop",
        action="append",
        default=None,
        help="Override crop: PAGE:x0,y0,x1,y1 in rendered pixels.",
    )
    parser.add_argument(
        "--patch-radius",
        type=int,
        default=3,
        help="Pixel radius for median RGB sampling. Default: 3.",
    )
    parser.add_argument(
        "--output-prefix",
        default="vergne_nitrilase_screen",
        help="Prefix for output CSV files.",
    )
    parser.add_argument(
        "--intermediate-dir",
        type=Path,
        default=None,
        help="If set, write long/binary/matrix audit CSVs here",
    )
    return parser.parse_args()


def main() -> None:
    """Run PDF extraction, sequence download, and CSV export."""

    args = parse_args()

    if not args.pdf.exists():
        raise FileNotFoundError(args.pdf)

    if args.intermediate_dir is not None:
        audit_dir = args.intermediate_dir
        ensure_dir(audit_dir)
        for sub in ["rendered_pages", "overlays", "crops", "cell_samples"]:
            ensure_dir(audit_dir / sub)

    explicit_crops = parse_crop_args(args.crop)
    doc = fitz.open(args.pdf)

    all_cells: List[dict] = []
    all_enzyme_rows: List[pd.DataFrame] = []
    detected_crops: Dict[int, CropBox] = {}

    seen_nit_ids: set[str] = set()
    for page_num in args.pages:
        extraction = extract_page(
            doc=doc,
            page_num_1based=page_num,
            zoom=args.zoom,
            explicit_crop=explicit_crops.get(page_num),
            outdir=audit_dir,
            patch_radius=args.patch_radius,
            seen_nit_ids=seen_nit_ids,
        )
        seen_nit_ids.update(extraction.enzyme_rows["Nitrilase ID"].str.upper())
        all_cells.extend(extraction.cell_records)

        enzymes = extraction.enzyme_rows.copy()
        enzymes["page"] = page_num
        all_enzyme_rows.append(enzymes)
        detected_crops[page_num] = extraction.crop

        print(
            f"Page {page_num}: extracted {len(extraction.enzyme_rows)} enzymes x "
            f"{len(SUBSTRATE_IDS)} substrates; crop={extraction.crop}"
        )

    long_df = pd.DataFrame(all_cells)
    enzyme_df = pd.concat(all_enzyme_rows, ignore_index=True).drop_duplicates(
        subset=["Nitrilase ID"]
    )
    substrates_df = substrates_reference_table()
    matrix_df = build_activity_matrix(long_df, enzyme_df)

    accessions = (
        long_df["UniProt ID"]
        .dropna()
        .astype(str)
        .str.strip()
        .loc[lambda s: s != ""]
        .unique()
        .tolist()
    )
    id_to_seq = download_seqs(accessions)
    missing_seq = sorted(set(accessions) - set(id_to_seq))
    if missing_seq:
        print(
            f"\nWARNING: omitting rows for {len(missing_seq)} enzymes without UniProt sequences."
        )
        print("First missing accessions:", missing_seq[:20])

    binary_df = build_seq_substrates_output(long_df, id_to_seq)
    binary_df[binary_df["Activity"] == 2] = 1
    binary_path = args.outdir / f"{args.output_prefix}_binary.csv"
    binary_df.to_csv(binary_path, index=False)

    if args.intermediate_dir is not None:
        inter = args.intermediate_dir
        prefix = args.output_prefix
        long_df.to_csv(inter / f"{prefix}_long.csv", index=False)
        long_df[
            [
                "Nitrilase ID",
                "UniProt ID",
                "Substrate ID",
                "Substrate SMILES",
                "ActivityBinary",
                "ActivityClass",
                "ActivityLabel",
            ]
        ].to_csv(inter / f"{prefix}_final_metadata.csv", index=False)
        enzyme_df.to_csv(inter / f"{prefix}_enzymes.csv", index=False)
        substrates_df.to_csv(inter / f"{prefix}_substrates.csv", index=False)
        matrix_df.to_csv(inter / f"{prefix}_matrix.csv", index=False)
        write_detected_crops(inter, detected_crops)

    print("\nWrote:")
    print(f"  {binary_path} ({len(binary_df)} rows, columns {FINAL_COLS})")
    print("\nActivity counts in final SEQ/SUBSTRATES output:")
    print(binary_df["Activity"].value_counts(dropna=False).sort_index().to_string())
    if args.intermediate_dir is not None:
        print(f"  Intermediate CSVs under {args.intermediate_dir}")
    print(f"  Audit PNGs/CSVs under {audit_dir}")
    print("\nActivity counts (all extracted cells):")
    print(long_df["ActivityLabel"].value_counts(dropna=False).to_string())


if __name__ == "__main__":
    main()
