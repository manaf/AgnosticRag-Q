import pandas as pd
import re

INPUT_CSV = "D:\\LLM\\LLM_Tests\\LLMs_Tests\\RAG\\AgnosticRag-Q\\rag_data\\my_csvs\\docs\\claims_300.csv"
OUTPUT_TXT = "D:\\LLM\\LLM_Tests\\LLMs_Tests\\RAG\\AgnosticRag-Q\\rag_data\\claims_paragraphs_300_2me.txt"

PLACEHOLDERS = {"no data", "n/a", "na", "null", "none", "-"}

def norm(v: str) -> str:
    """Trim, collapse spaces, normalize commas."""
    v = ("" if v is None else str(v))
    v = v.strip()
    v = re.sub(r"\s+", " ", v)
    v = re.sub(r"\s*,\s*", ", ", v)
    return v

def safe(v, default="No Data") -> str:
    if pd.isna(v):
        return default
    s = norm(v)
    if not s or s.lower() in PLACEHOLDERS:
        return default
    return s

def row_to_qdrant_paragraph(row: pd.Series) -> str:
    # core fields
    claim_type = safe(row.get("ClaimType"))
    start_type = safe(row.get("InitialEncounterStartType"))
    end_type = safe(row.get("Initial_EncounterEndType"))
    enc_type = safe(row.get("Initial_EncounterType"))

    payer = safe(row.get("Initial_PayerId"))
    plan = safe(row.get("Initial_PlanName"))
    status = safe(row.get("Initial_Claimstatus"))

    pdx = safe(row.get("Initial_PrincipalDiagnosisCode"))
    sdx = safe(row.get("Initial_SecondaryDiagnosisCode"))
    denial = safe(row.get("Initial_ActivityDenialCode"))

    # readable paragraph (good for LLM + embeddings)
    parts = []
    parts.append(
        f"Outpatient ({claim_type}) claim. Initial encounter: {start_type}; end: {end_type}. "
        f"Encounter type: {enc_type}."
    )
    parts.append(f"Payer {payer}, plan {plan}. Status: {status}.")
    parts.append(f"Principal diagnosis: {pdx}.")
    parts.append("Secondary diagnosis: " + (sdx if sdx != "No Data" else "No Data provided") + ".")
    parts.append(f"Denial code: {denial}.")

    paragraph = " ".join(parts)

    # facts tail (anchors tokens for similarity search)
    facts = (
        f"Facts: ClaimType={claim_type}; Initial_PayerId={payer}; Initial_PlanName={plan}; "
        f"Initial_Claimstatus={status}; Initial_PrincipalDiagnosisCode={pdx}; "
        f"Initial_SecondaryDiagnosisCode={sdx}; Initial_ActivityDenialCode={denial}"
    )

    # one line output
    return norm(paragraph + " " + facts)

def csv_to_txt(csv_path: str, txt_path: str) -> None:
    df = pd.read_csv(csv_path)
    with open(txt_path, "w", encoding="utf-8") as f:
        for _, row in df.iterrows():
            f.write(row_to_qdrant_paragraph(row) + "\n")

if __name__ == "__main__":
    csv_to_txt(INPUT_CSV, OUTPUT_TXT)
    print(f"Wrote paragraphs to: {OUTPUT_TXT}")
