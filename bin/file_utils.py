"""Module containing some helper scripts"""
import pickle
from typing import Any
import os

import pandas as pd


def pickle_obj(obj: Any, outfile: str = "temp_dir/temp.p") -> None:
    """pickle_obj.

    Helper fn to pickle object

    Args:
        obj (Any): obj
        outfile (str): outfile

    Returns:
        None
    """
    with open(outfile, "wb") as fp:
        pickle.dump(obj, fp)


def pickle_load(infile: str = "temp_dir/temp.p") -> Any:
    """pickle_load.

    Args:
        infile (str): infile, the name of input object

    Returns:
        Any: the object loaded from pickled file

    """
    with open(infile, "rb") as fp:
        return pickle.load(fp)


def drop_rows_without_seq(df: pd.DataFrame, seq_col: str = "SEQ") -> pd.DataFrame:
    """
    Remove rows where protein sequence is missing or blank

    Args:
        df (pd.DataFrame): Table containing a sequence column
        seq_col (str): Name of the sequence column

    Returns:
        pd.DataFrame: all rows with non-empty sequence string
    """

    if seq_col not in df.columns:
        return df.copy()
    seq = df[seq_col]
    keep = seq.notna() & seq.astype(str).str.strip().ne("")
    return df.loc[keep].copy()


def make_dir(filename: str) -> None:
    """make_dir.

    Makes the directory that should contain this file

    Args:
        filename (str): filename

    Returns:
        None
    """
    # Make outdir if it doesn't exist
    out_folder = os.path.dirname(filename)
    os.makedirs(out_folder, exist_ok=True)
