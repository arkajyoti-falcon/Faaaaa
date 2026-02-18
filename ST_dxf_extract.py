# app.py
# Stage 3 (final):
# Upload DXF -> extract INSERT blocks -> remove noise -> map Mechanical->Actual using backend XLSX
# -> detect unmapped -> call Groq API (always) to predict Actual Name for unmapped
# -> show final table: Actual Name, Count, X, Y, Z (avg), Mapping flag, AI confidence (if AI)
# -> sorted by (X,Y,Z)
#
# Install:
#   pip install streamlit ezdxf pandas openpyxl requests
#
# Put this file next to:
#   CBS_Component_Mapping.xlsx
#
# Run:
#   streamlit run app.py
#
# API Key:
#   Windows PowerShell:  $env:GROQ_API_KEY="YOUR_KEY"
#   Linux/macOS:        export GROQ_API_KEY="YOUR_KEY"

import base64
import json
import os
import re
import tempfile
from collections import defaultdict

import ezdxf
import pandas as pd
import requests
import streamlit as st
from dotenv import load_dotenv


import streamlit.components.v1 as components


load_dotenv()

# -------------------- CONFIG --------------------
MAPPING_FILE = "CBS_Component_Mapping.xlsx"  # backend mapping file
GROQ_BASE_URL = "https://api.groq.com/openai/v1"
GROQ_MODEL = "openai/gpt-oss-120b"

# Noise rules (aggressive)
NOISE_PREFIXES = ("*",)        # drops *U### and any *... anonymous/dynamic blocks
NOISE_CONTAINS = ("$0$",)      # drops xref-style names
NOISE_EXACT = {"GENAXEH"}      # drafting helpers
NOISE_REGEX = re.compile(r"^(TITLE BLOCK.*|FAL_TTL_.*|_ACMFILLED.*)$", re.IGNORECASE)

FAL_CODE_RE = re.compile(r"(FAL_[A-Z0-9_]+)(?:\.\d+)?", re.IGNORECASE)

# --- Background music ---
BACKGROUND_MUSIC_FILE = "DrINsaNE - JUST A BOY (Lyrics) Japanese Rap Song.mp3"


def play_background_music():
    """Play background music hidden, using components.html with base64-encoded audio."""
    if not os.path.exists(BACKGROUND_MUSIC_FILE):
        return
    with open(BACKGROUND_MUSIC_FILE, "rb") as f:
        audio_b64 = base64.b64encode(f.read()).decode()

    # First, inject CSS to hide the component iframe container
    st.markdown(
        """
        <style>
            iframe[title="streamlit_components_v1.html"] {
                display: none !important;
            }
            /* Also hide parent containers of 0/1 height iframes */
            .element-container:has(iframe[title="streamlit_components_v1.html"]) {
                display: none !important;
                height: 0 !important;
                margin: 0 !important;
                padding: 0 !important;
                overflow: hidden !important;
            }
        </style>
        """,
        unsafe_allow_html=True,
    )

    # Render audio inside components.html — height=10 ensures the browser runs the script
    components.html(
        f"""
        <audio autoplay loop>
            <source src="data:audio/mp3;base64,{audio_b64}" type="audio/mpeg">
        </audio>
        <script>
            var a = document.querySelector('audio');
            if (a) {{
                a.volume = 1.0;
                var p = a.play();
                if (p) {{
                    p.catch(function() {{
                        // Autoplay blocked — start on first user interaction in parent
                        try {{
                            window.parent.document.addEventListener('click', function go() {{
                                a.play();
                                window.parent.document.removeEventListener('click', go);
                            }});
                        }} catch(e) {{}}
                    }});
                }}
            }}
        </script>
        """,
        height=10,
    )

# -------------------- HELPERS --------------------
def is_noise_block_name(name: str) -> bool:
    if not name:
        return True
    n = str(name).strip()
    if not n:
        return True
    up = n.upper()

    if up in NOISE_EXACT:
        return True

    for p in NOISE_PREFIXES:
        if up.startswith(p):
            return True

    for c in NOISE_CONTAINS:
        if c in n:
            return True

    if NOISE_REGEX.match(n):
        return True

    if up.startswith("FAL_BLK_ATT_"):
        return True

    return False


def extract_base_fal_code(s: str) -> str:
    if not s:
        return ""
    m = FAL_CODE_RE.search(str(s).upper())
    return m.group(1).upper() if m else ""


def normalize_mech_key(s: str) -> str:
    """
    Normalize a mechanical name to a stable key.
    Examples:
      'FAL_FS002V02(Without weighing)' -> 'FAL_FS002V02'
      'FAL_FS002V02.1' -> 'FAL_FS002V02'
      'FAL_FS002V02' -> 'FAL_FS002V02'
    """
    if not s:
        return ""
    s = str(s).strip().upper()
    fal = extract_base_fal_code(s)
    if fal:
        return fal
    m = re.match(r"^[A-Z0-9_]+", s)
    return m.group(0) if m else s


@st.cache_data(show_spinner=False)
def load_mapping():
    if not os.path.exists(MAPPING_FILE):
        raise FileNotFoundError(
            f"Backend mapping file not found: {MAPPING_FILE}. "
            f"Keep it in the same folder as app.py (or update MAPPING_FILE)."
        )

    df = pd.read_excel(MAPPING_FILE)
    if "Mechanical Name" not in df.columns or "Actual Name" not in df.columns:
        raise ValueError("Mapping XLSX must contain columns: 'Mechanical Name', 'Actual Name'")

    exact_lookup = {}
    norm_lookup = {}

    for _, r in df.iterrows():
        mech = str(r.get("Mechanical Name") or "").strip()
        actual = str(r.get("Actual Name") or "").strip()
        if not mech or not actual:
            continue

        mech_up = mech.upper()
        exact_lookup.setdefault(mech_up, actual)

        norm = normalize_mech_key(mech_up)
        if norm:
            norm_lookup.setdefault(norm, actual)

    # allowed actual names list
    actual_names = sorted(set(exact_lookup.values()))

    # compact mapping pairs for prompt context
    mapping_pairs = df[["Mechanical Name", "Actual Name"]].dropna().copy()
    mapping_pairs["Mechanical Name"] = mapping_pairs["Mechanical Name"].astype(str)
    mapping_pairs["Actual Name"] = mapping_pairs["Actual Name"].astype(str)

    return exact_lookup, norm_lookup, actual_names, mapping_pairs


def read_dxf_inserts(dxf_path: str):
    try:
        doc, _aud = ezdxf.recover.readfile(dxf_path)
    except Exception:
        doc = ezdxf.readfile(dxf_path)

    msp = doc.modelspace()

    inserts = []
    total_inserts = 0
    removed_noise = 0

    for e in msp.query("INSERT"):
        total_inserts += 1
        name = getattr(e.dxf, "name", None)

        if is_noise_block_name(name):
            removed_noise += 1
            continue

        # position
        x = y = z = None
        try:
            p = e.dxf.insert
            x = float(getattr(p, "x", 0.0))
            y = float(getattr(p, "y", 0.0))
            z = float(getattr(p, "z", 0.0))
        except Exception:
            pass

        inserts.append({"component_name": str(name).strip(), "x": x, "y": y, "z": z})

    return inserts, {"total_inserts": total_inserts, "removed_noise": removed_noise, "kept": len(inserts)}


def groq_api_key():
    try:
        k = st.secrets.get("GROQ_API_KEY", None)
        if k:
            return k
    except Exception:
        pass
    return os.getenv("GROQ_API_KEY")


def build_mapping_context_text(mapping_pairs_df: pd.DataFrame, max_chars: int = 60000) -> str:
    """
    Provide the mapping sheet to the prompt as a compact 'mech => actual' list.
    Truncate to avoid oversized prompts.
    """
    lines = []
    used = 0
    for mech, actual in zip(mapping_pairs_df["Mechanical Name"], mapping_pairs_df["Actual Name"]):
        line = f"{str(mech).strip()} => {str(actual).strip()}"
        if used + len(line) + 1 > max_chars:
            break
        lines.append(line)
        used += len(line) + 1
    return "\n".join(lines)


def build_system_prompt() -> str:
    return (
        "Role: You are a senior Warehouse Automation Solution Architect specializing in Cross Belt Sorter (CBS) "
        "CAD standardization and BOM extraction.\n\n"
        "Task: Map AutoCAD DXF block names (mechanical identifiers) to the correct standardized CBS 'Actual Name'.\n\n"
        "Inputs you will receive:\n"
        "1) A reference mapping list in the format: Mechanical Name => Actual Name.\n"
        "2) A strict allow-list of permitted Actual Names.\n"
        "3) A list of unmapped mechanical component names to classify.\n\n"
        "Rules:\n"
        "- Choose the best matching Actual Name ONLY from the allow-list.\n"
        "- Base your decision primarily on the reference mapping patterns.\n"
        "- Use mechanical-code similarity (e.g., same FAL_ prefix family), bracket hints, and naming patterns.\n"
        "- Do NOT invent new Actual Names.\n"
        "- If the mapping is unclear or risky, output actual_name as \"UNKNOWN\".\n\n"
        "Output requirements:\n"
        "- Return JSON only (no commentary).\n"
        "- Provide one prediction per input mechanical_name.\n"
        "- Include a confidence score from 0.0 to 1.0.\n"
    )


def groq_predict_actual_names(unmapped_components, actual_names, mapping_context):
    """
    unmapped_components: list[str]
    returns dict[str -> {"actual_name": str, "confidence": float}]
    """
    key = groq_api_key()
    if not key:
        raise RuntimeError("GROQ_API_KEY not found in environment or st.secrets.")

    url = f"{GROQ_BASE_URL}/chat/completions"
    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}

    system = build_system_prompt()

    # chunk to avoid token blowups
    CHUNK = 40
    results = {}

    for i in range(0, len(unmapped_components), CHUNK):
        chunk = unmapped_components[i : i + CHUNK]

        user = (
            "REFERENCE MAPPING (Mechanical Name => Actual Name):\n"
            f"{mapping_context}\n\n"
            "ALLOWED ACTUAL NAMES (choose one of these or UNKNOWN):\n"
            f"{json.dumps(actual_names, ensure_ascii=False)}\n\n"
            "UNMAPPED MECHANICAL COMPONENT NAMES:\n"
            f"{json.dumps(chunk, ensure_ascii=False)}\n\n"
            "Return JSON ONLY in this exact format:\n"
            "{\n"
            "  \"predictions\": [\n"
            "    {\"mechanical_name\": \"...\", \"actual_name\": \"...\", \"confidence\": 0.0}\n"
            "  ]\n"
            "}\n"
        )

        payload = {
            "model": GROQ_MODEL,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "temperature": 0,
            "response_format": {"type": "json_object"},
        }

        resp = requests.post(url, headers=headers, json=payload, timeout=90)
        resp.raise_for_status()

        content = resp.json()["choices"][0]["message"]["content"] or ""
        try:
            obj = json.loads(content)
        except Exception:
            # if model returns invalid json, mark unknown
            for name in chunk:
                results[name] = {"actual_name": "UNKNOWN", "confidence": 0.0}
            continue

        preds = obj.get("predictions", []) if isinstance(obj, dict) else []
        seen = set()

        for p in preds:
            mn = str(p.get("mechanical_name", "")).strip()
            an = str(p.get("actual_name", "UNKNOWN")).strip()
            cf = p.get("confidence", 0.0)
            try:
                cf = float(cf)
            except Exception:
                cf = 0.0

            if mn:
                # enforce allow-list
                if an != "UNKNOWN" and an not in actual_names:
                    an = "UNKNOWN"
                    cf = 0.0

                results[mn] = {"actual_name": an, "confidence": max(0.0, min(1.0, cf))}
                seen.add(mn)

        for name in chunk:
            if name not in results and name not in seen:
                results[name] = {"actual_name": "UNKNOWN", "confidence": 0.0}

    return results


def map_component_to_actual(component_name, exact_lookup, norm_lookup):
    """
    Returns (actual_name or None, mapping_source)
    mapping_source: "DIRECT" or None
    """
    if not component_name:
        return None, None

    comp_up = str(component_name).strip().upper()
    if comp_up in exact_lookup:
        return exact_lookup[comp_up], "DIRECT"

    norm = normalize_mech_key(comp_up)
    if norm and norm in norm_lookup:
        return norm_lookup[norm], "DIRECT"

    return None, None


def aggregate_final_table(inserts, exact_lookup, norm_lookup, ai_predictions):
    """
    Group by Actual Name after applying direct/AI mapping.
    Output columns: Actual Name, Count, X,Y,Z(avg), AI_Generated(bool), AI_Confidence(if AI)
    """
    agg = defaultdict(lambda: {
        "count": 0,
        "sx": 0.0, "sy": 0.0, "sz": 0.0, "pos_n": 0,
        "ai_used": False,
        "conf_sum": 0.0, "conf_n": 0
    })

    for it in inserts:
        mech = it["component_name"]

        actual, src = map_component_to_actual(mech, exact_lookup, norm_lookup)
        conf = 1.0

        if actual is None:
            pred = ai_predictions.get(mech, {"actual_name": "UNKNOWN", "confidence": 0.0})
            if pred.get("actual_name") and pred["actual_name"] != "UNKNOWN":
                actual = pred["actual_name"]
                src = "AI"
                conf = float(pred.get("confidence", 0.0) or 0.0)
            else:
                actual = mech  # keep visible
                src = "UNMAPPED"
                conf = 0.0

        a = agg[actual]
        a["count"] += 1

        x, y, z = it.get("x"), it.get("y"), it.get("z")
        if x is not None and y is not None and z is not None:
            a["sx"] += x; a["sy"] += y; a["sz"] += z
            a["pos_n"] += 1

        if src == "AI":
            a["ai_used"] = True
            a["conf_sum"] += conf
            a["conf_n"] += 1

    rows = []
    for actual_name, a in agg.items():
        if a["pos_n"] > 0:
            ax = a["sx"] / a["pos_n"]
            ay = a["sy"] / a["pos_n"]
            az = a["sz"] / a["pos_n"]
        else:
            ax = ay = az = None

        ai_conf = (a["conf_sum"] / a["conf_n"]) if a["conf_n"] > 0 else None

        rows.append({
            "Actual Name": actual_name,
            "Count": a["count"],
            "X": ax, "Y": ay, "Z": az,
            "AI_Generated": bool(a["ai_used"]),
            "AI_Confidence": ai_conf,
        })

    df = pd.DataFrame(rows)

    # Sort by position (X,Y,Z). Missing positions go bottom.
    if not df.empty:
        df["_X"] = df["X"].fillna(1e18)
        df["_Y"] = df["Y"].fillna(1e18)
        df["_Z"] = df["Z"].fillna(1e18)
        df = df.sort_values(by=["_X", "_Y", "_Z", "Actual Name"], ascending=[True, True, True, True])
        df = df.drop(columns=["_X", "_Y", "_Z"])

    return df


# -------------------- Streamlit UI --------------------
st.set_page_config(page_title="CBS DXF → Final Summary (Stage 3)", layout="wide")

# ---- Background music ----
play_background_music()

st.title("FAAAAAAAAA)")
st.caption("Upload DXF → extract components → remove noise → map to Actual Name → AI for unmapped → final table sorted by (X,Y,Z).")

uploaded = st.file_uploader("Upload DXF", type=["dxf"])

if uploaded:
    # backend mapping
    try:
        exact_lookup, norm_lookup, actual_names, mapping_pairs = load_mapping()
    except Exception as ex:
        st.error(str(ex))
        st.stop()

    # save upload to disk for ezdxf
    with tempfile.NamedTemporaryFile(delete=False, suffix=".dxf") as tmp:
        tmp.write(uploaded.getbuffer())
        dxf_path = tmp.name

    # extract + noise removal
    try:
        inserts, stats = read_dxf_inserts(dxf_path)
    except Exception as ex:
        st.error(f"Failed to process DXF: {ex}")
        st.stop()

    # detect unmapped mechanical components (unique)
    unmapped = []
    seen = set()
    for it in inserts:
        mech = it["component_name"]
        actual, _ = map_component_to_actual(mech, exact_lookup, norm_lookup)
        if actual is None and mech not in seen:
            seen.add(mech)
            unmapped.append(mech)

    st.info(
        f"Modelspace INSERTs: {stats['total_inserts']} | "
        f"Noise removed: {stats['removed_noise']} | "
        f"Kept INSERTs: {stats['kept']} | "
        f"Unmapped component types: {len(unmapped)}"
    )

    # ALWAYS call AI if there are unmapped components
    ai_predictions = {}
    if len(unmapped) > 0:
        try:
            mapping_context = build_mapping_context_text(mapping_pairs, max_chars=60000)
            with st.spinner("Predicting Actual Names for unmapped components using Groq AI..."):
                ai_predictions = groq_predict_actual_names(unmapped, actual_names, mapping_context)
        except Exception as ex:
            st.error(f"Groq AI mapping failed: {ex}")
            ai_predictions = {}

    # final table
    df_final = aggregate_final_table(inserts, exact_lookup, norm_lookup, ai_predictions)

    st.subheader("Final Table (Actual Name, Count, X, Y, Z) — Sorted by Position")
    st.dataframe(df_final, use_container_width=True, hide_index=True)
