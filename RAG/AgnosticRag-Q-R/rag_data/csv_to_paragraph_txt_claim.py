import pandas as pd

INPUT_CSV = "D:\\LLM\\LLM_Tests\\LLMs_Tests\\RAG\\AgnosticRag-Q\\rag_data\\my_csvs\\docs\\claims_300.csv"
OUTPUT_TXT = "D:\\LLM\\LLM_Tests\\LLMs_Tests\\RAG\\AgnosticRag-Q\\rag_data\\claims_paragraphs_300.txt"

def safe(v: str, default: str = "") -> str:
    """Normalize missing / placeholder values."""
    if pd.isna(v):
        return default
    v = str(v).strip()
    if v.lower() in {"no data", "n/a", "na", "null", "none", ""}:
        return default
    return v


def row_to_paragraph(row: pd.Series) -> str:
    claim_type = safe(row.get("ClaimType"))
    start_type = safe(row.get("InitialEncounterStartType")).lower()
    end_type = safe(row.get("Initial_EncounterEndType")).lower()
    encounter_type = safe(row.get("Initial_EncounterType")).lower()

    payer = safe(row.get("Initial_PayerId"))
    plan = safe(row.get("Initial_PlanName"))
    status = safe(row.get("Initial_Claimstatus")).lower()

    principal_dx = safe(row.get("Initial_PrincipalDiagnosisCode"))
    secondary_dx = safe(row.get("Initial_SecondaryDiagnosisCode"))

    denial_code = safe(row.get("Initial_ActivityDenialCode"))

    parts = []

    parts.append(
        f"This is an outpatient ({claim_type}) claim where the initial encounter was {start_type} "
        f"and ended with {end_type}. The encounter type was {encounter_type}."
    )

    parts.append(
        f"The claim is associated with payer {payer} under plan {plan}, "
        f"and its current status is {status}."
    )

    if principal_dx:
        parts.append(f"The principal diagnosis code recorded is {principal_dx}.")

    if secondary_dx:
        parts.append(f"Secondary diagnosis codes include {secondary_dx}.")
    else:
        parts.append("No secondary diagnosis information was provided.")

    if denial_code:
        parts.append(
            f"The claim was denied with the activity denial code {denial_code}."
        )

    # Join into ONE LINE (important for your requirement)
    paragraph = " ".join(parts)
    return paragraph


def csv_to_paragraph_txt(csv_path: str, txt_path: str):
    df = pd.read_csv(csv_path)

    with open(txt_path, "w", encoding="utf-8") as f:
        for _, row in df.iterrows():
            paragraph = row_to_paragraph(row)
            f.write(paragraph + "\n")


if __name__ == "__main__":
    csv_to_paragraph_txt(INPUT_CSV, OUTPUT_TXT)
    print(f"Paragraph file written to: {OUTPUT_TXT}")
