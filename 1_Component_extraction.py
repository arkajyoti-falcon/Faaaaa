# app.py
import re
import math
from typing import Dict, Any, Optional, Tuple, List

import pandas as pd
import streamlit as st
import openpyxl


# ----------------------------- Helpers -----------------------------
def _to_int(v) -> int:
    if v is None:
        return 0
    try:
        if pd.isna(v):
            return 0
    except Exception:
        pass

    if isinstance(v, bool):
        return int(v)
    if isinstance(v, (int, float)):
        if isinstance(v, float) and math.isnan(v):
            return 0
        return int(round(float(v)))

    s = str(v).strip()
    if s == "" or s.lower() in ("nan", "none", "null"):
        return 0
    m = re.search(r"-?\d+(\.\d+)?", s)
    if not m:
        return 0
    return int(round(float(m.group(0))))


def normalize_sheet_name(s: str) -> str:
    return re.sub(r"\s+", " ", str(s or "")).strip().lower()


def visible_sheetnames(wb: openpyxl.Workbook) -> List[str]:
    out = []
    for name in wb.sheetnames:
        ws = wb[name]
        if getattr(ws, "sheet_state", "visible") == "visible":
            out.append(name)
    return out


def pick_costing_sheet_visible_only(wb: openpyxl.Workbook) -> str:
    vis = visible_sheetnames(wb)
    if not vis:
        raise ValueError("No visible worksheets found in the workbook.")

    want_loop = normalize_sheet_name("Loop CBS")
    want_linear = normalize_sheet_name("Linear CBS")
    norm_map = {normalize_sheet_name(n): n for n in vis}

    if want_loop in norm_map:
        return norm_map[want_loop]
    if want_linear in norm_map:
        return norm_map[want_linear]

    for n in vis:
        if normalize_sheet_name(n).startswith(want_loop):
            return n
    for n in vis:
        if normalize_sheet_name(n).startswith(want_linear):
            return n

    raise ValueError(
        "Could not find a visible sheet matching 'Loop CBS' or 'Linear CBS'. "
        f"Visible sheets: {vis}"
    )


def find_sheet_by_name_tolerant(wb: openpyxl.Workbook, desired: str) -> Optional[str]:
    want = normalize_sheet_name(desired)
    norm_map = {normalize_sheet_name(n): n for n in wb.sheetnames}
    if want in norm_map:
        return norm_map[want]
    for n in wb.sheetnames:
        if normalize_sheet_name(n).startswith(want):
            return n
    return None


def find_cell(ws, needle: str) -> Optional[Tuple[int, int]]:
    tgt = needle.strip().lower()
    for row in ws.iter_rows():
        for c in row:
            if isinstance(c.value, str) and c.value.strip().lower() == tgt:
                return (c.row, c.column)
    return None


def read_section_kv(ws, section_header: str) -> Dict[str, Any]:
    pos = find_cell(ws, section_header)
    if not pos:
        raise ValueError(f"Could not find '{section_header}' header in the selected sheet.")

    start_row, header_col = pos
    label_col = header_col
    value_col = header_col + 1

    kv: Dict[str, Any] = {}
    blanks = 0

    for r in range(start_row + 1, ws.max_row + 1):
        label = ws.cell(r, label_col).value
        value = ws.cell(r, value_col).value

        if label is None or (isinstance(label, str) and label.strip() == ""):
            blanks += 1
            if blanks >= 2:
                break
            continue
        blanks = 0

        if isinstance(label, str):
            s = label.strip().lower()
            if not (s.startswith("enter") or s.startswith("select")):
                break

        kv[str(label).strip()] = value

    return kv


def extract_induct_counts_no_calc(kv: Dict[str, Any]) -> Dict[str, int]:
    out = {
        "total_feedlines": 0,
        "intelligent_angle_merge": 0,
        "buffer_conveyor": 0,
        "orientation_loading_conveyor": 0,
        "spacing_conveyor": 0,
        "receiving_conveyor": 0,
    }

    for k, v in kv.items():
        kl = k.lower()

        if "total number of inducts" in kl:
            out["total_feedlines"] = _to_int(v)
        elif "angle merge" in kl:
            out["intelligent_angle_merge"] = _to_int(v)
        elif "short buffer" in kl:
            out["buffer_conveyor"] = _to_int(v)
        elif "spacing conveyor" in kl:
            out["spacing_conveyor"] = _to_int(v)
        elif "orientation conveyor" in kl:
            out["orientation_loading_conveyor"] = _to_int(v)
        elif "single operator loading conveyor" in kl:
            out["orientation_loading_conveyor"] = _to_int(v)
        elif "loading conveyor" in kl and "operator" not in kl:
            out["orientation_loading_conveyor"] = _to_int(v)
        elif "receiving conveyor" in kl:
            out["receiving_conveyor"] = _to_int(v)

    return out


# ----------------------------- Output Chutes: smart non-AI classifier -----------------------------
EXCLUDE_CHUTE_KEYWORDS = [
    # sensors + IO + electrical/instrumentation typically not the chute itself
    "sensor", "sensors", "i/o", " io ", "input", "output",
    "wiring", "cable", "connector", "terminal",
    "plc", "relay", "module", "panel",
    "lamp", "light", "indicator", "beacon",
    "switch", "photoeye", "photocell", "scanner",
    "power", "supply", "psu",
]

def _looks_like_accessory(desc: str) -> bool:
    d = " " + desc.lower().strip() + " "
    return any(k in d for k in EXCLUDE_CHUTE_KEYWORDS)

def _looks_like_chute(desc: str) -> bool:
    d = desc.lower()
    if "chute" not in d:
        return False
    # if it's clearly an accessory/sub-part, exclude
    if _looks_like_accessory(desc):
        return False
    return True


def extract_output_chutes(uploaded_file, wb: openpyxl.Workbook) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Returns:
      - final_chutes_df : only real chutes
      - excluded_df     : chute-like rows excluded as accessories (for transparency)
    """
    sheet = find_sheet_by_name_tolerant(wb, "Destinations")
    if not sheet:
        raise ValueError("Sheet 'Destinations' not found (even after normalization).")

    uploaded_file.seek(0)
    df = pd.read_excel(uploaded_file, sheet_name=sheet)
    df.columns = [str(c).strip() for c in df.columns]

    desc_col = None
    qty_col = None
    for c in df.columns:
        cl = c.lower()
        if cl == "description":
            desc_col = c
        if cl in ("qty", "quantity"):
            qty_col = c

    if desc_col is None or qty_col is None:
        raise ValueError(
            f"'Destinations' sheet must contain columns 'Description' and 'Qty'. Found: {list(df.columns)}"
        )

    base = df[[desc_col, qty_col]].copy()
    base[desc_col] = base[desc_col].astype(str).fillna("").str.strip()
    base[qty_col] = base[qty_col].apply(_to_int)

    # rows that mention chute and have qty
    chute_like = base[(base[qty_col] != 0) & (base[desc_col].str.contains("chute", case=False, na=False))].copy()

    if chute_like.empty:
        return (
            pd.DataFrame(columns=["Chute Description", "Qty"]),
            pd.DataFrame(columns=["Description", "Qty", "Reason"])
        )

    chute_like["is_real_chute"] = chute_like[desc_col].apply(_looks_like_chute)
    chute_like["Reason"] = chute_like[desc_col].apply(
        lambda x: "Excluded: accessory/IO/sensor/etc." if _looks_like_accessory(x) else ""
    )

    included = chute_like[chute_like["is_real_chute"]].copy()
    excluded = chute_like[~chute_like["is_real_chute"]].copy()

    if included.empty:
        final_df = pd.DataFrame(columns=["Chute Description", "Qty"])
    else:
        final_df = (
            included.groupby(desc_col, as_index=False)[qty_col]
            .sum()
            .rename(columns={desc_col: "Chute Description", qty_col: "Qty"})
            .sort_values("Chute Description")
            .reset_index(drop=True)
        )
        final_df["Qty"] = final_df["Qty"].astype(int)

    excluded_df = excluded.rename(columns={desc_col: "Description", qty_col: "Qty"})[["Description", "Qty", "Reason"]]
    excluded_df["Qty"] = excluded_df["Qty"].astype(int)

    return final_df, excluded_df


# ----------------------------- Streamlit UI -----------------------------
st.set_page_config(page_title="CBS Costing Extractor", layout="wide")
st.title("CBS Costing Extractor: Induct + Output Chutes")

uploaded = st.file_uploader("Upload costing workbook (.xlsx)", type=["xlsx"])
hide_zero = st.checkbox("Hide induct components with 0 count", value=True)
show_excluded = st.checkbox("Show excluded chute-related rows (sensors/IO/etc.)", value=True)

if uploaded:
    try:
        wb = openpyxl.load_workbook(uploaded, data_only=True)

        # -------- INDUCT (visible sheets only) --------
        costing_sheet = pick_costing_sheet_visible_only(wb)
        ws_costing = wb[costing_sheet]

        st.header("Induct")
        st.success(f"Using VISIBLE sheet: {costing_sheet}")

        main_kv = read_section_kv(ws_costing, "Main Inducts")
        induct_counts = extract_induct_counts_no_calc(main_kv)

        c1, c2, c3, c4, c5, c6 = st.columns(6)
        c1.metric("Total Feedlines", induct_counts["total_feedlines"])
        c2.metric("Intelligent Merge", induct_counts["intelligent_angle_merge"])
        c3.metric("Buffer Conveyor", induct_counts["buffer_conveyor"])
        c4.metric("Orientation / Loading", induct_counts["orientation_loading_conveyor"])
        c5.metric("Spacing Conveyor", induct_counts["spacing_conveyor"])
        c6.metric("Receiving Conveyor", induct_counts["receiving_conveyor"])

        induct_df = pd.DataFrame(
            [
                {"Component": "Intelligent Angle Merge Conveyor", "Count": induct_counts["intelligent_angle_merge"]},
                {"Component": "Buffer Conveyor", "Count": induct_counts["buffer_conveyor"]},
                {"Component": "Orientation / Loading Conveyor", "Count": induct_counts["orientation_loading_conveyor"]},
                {"Component": "Spacing Conveyor", "Count": induct_counts["spacing_conveyor"]},
                {"Component": "Receiving Conveyor", "Count": induct_counts["receiving_conveyor"]},
            ]
        )
        if hide_zero:
            induct_df = induct_df[induct_df["Count"] != 0].reset_index(drop=True)

        st.subheader("Induct Components")
        st.dataframe(induct_df, use_container_width=True, hide_index=True)

        # -------- OUTPUT CHUTES --------
        st.header("Output Chutes")

        chutes_df, excluded_df = extract_output_chutes(uploaded, wb)

        st.subheader("Output Chutes (actual chute items only)")
        st.dataframe(chutes_df, use_container_width=True, hide_index=True)

        st.download_button(
            "Download Output Chutes CSV",
            data=chutes_df.to_csv(index=False).encode("utf-8"),
            file_name="output_chutes.csv",
            mime="text/csv",
        )

        if show_excluded:
            st.subheader("Excluded (chute-related accessories / IO / sensors etc.)")
            st.dataframe(excluded_df, use_container_width=True, hide_index=True)

        with st.expander("Debug: Raw key/value lines under 'Main Inducts'"):
            dbg = pd.DataFrame([{"Label": k, "Value": v} for k, v in main_kv.items()])
            dbg["Label"] = dbg["Label"].astype(str)
            dbg["Value"] = dbg["Value"].astype(str)  # avoids pyarrow mixed-type crash
            st.dataframe(dbg, use_container_width=True, hide_index=True)

    except Exception as e:
        st.error(str(e))
else:
    st.caption("Upload the costing workbook to extract Induct and Output Chutes sections.")