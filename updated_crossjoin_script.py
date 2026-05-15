from vllm import LLM, SamplingParams
import csv
import os
import json
import re
from pydantic import BaseModel, Field, ValidationError


# PYDANTIC SCHEMA

class OralCancerRisk(BaseModel):
    probability: int = Field(ge=0, le=100)


# FEATURE EXTRACTION

def extract_features(prompt: str):

    # -------------------------
    # AGE
    # -------------------------
    age_match = re.search(r"(\d+)\s*year old", prompt)
    age = int(age_match.group(1)) if age_match else "Unknown"

    # -------------------------
    # SEX
    # -------------------------
    sex = "Male" if "Male" in prompt else "Female" if "Female" in prompt else "Unknown"

    # -------------------------
    # TOBACCO (smoking variable)
    # -------------------------
    tobacco_match = re.search(r"smokes\s*(\d+)", prompt)
    tobacco = int(tobacco_match.group(1)) if tobacco_match else "Unknown"

    # -------------------------
    # ALCOHOL
    # -------------------------
    alcohol_match = re.search(r"drinks\s*(\d+)", prompt)
    alcohol = int(alcohol_match.group(1)) if alcohol_match else "Unknown"

    # -------------------------
    # HPV
    # -------------------------
    if "HPV" in prompt or "hpv" in prompt:
        if "Positive" in prompt:
            HPV = "Positive"
        elif "Negative" in prompt:
            HPV = "Negative"
        else:
            HPV = "Unknown"
    else:
        HPV = "Unknown"

    # -------------------------
    # SOCIOECONOMIC STATUS
    # -------------------------
    if "Low income" in prompt:
        socioeconomic_status = "Low"
    elif "Middle income" in prompt:
        socioeconomic_status = "Middle"
    elif "High income" in prompt:
        socioeconomic_status = "High"
    else:
        socioeconomic_status = "Unknown"

   #------------------------
   # FAMILY HISTORY
   # -------------------------

    if "has no family history of oral cancer" in prompt:
        family_history_oral_cancer = "has no"

    elif "has family history of oral cancer" in prompt:
        family_history_oral_cancer = "has"

    else:
        family_history_oral_cancer = "Unknown"


    # -------------------------
    # ORAL IRRITATION
    # -------------------------

    if "there is no evidence of chronic oral irritation" in prompt:
        chronic_oral_irritation = "is no"

    elif "there is evidence of chronic oral irritation" in prompt:
        chronic_oral_irritation = "is"

    else:
        chronic_oral_irritation = "Unknown"

    return (
        age,
        sex,
        tobacco,
        alcohol,
        HPV,
        socioeconomic_status,
        family_history_oral_cancer,
        chronic_oral_irritation
    )


# MAIN

def main():

    model_name = "/scratch/ummanath/language_models/Llama-3.1-8B-Instruct"

    llm = LLM(
        model=model_name,
        trust_remote_code=True,
        max_model_len=8192,
        gpu_memory_utilization=0.90
    )

    sampling_params = SamplingParams(
        temperature=0,
        max_tokens=30
    )

    input_csv = "new_clean_prompt_125k.csv"

    cases = []
    metadata = []

    # input data
    with open(input_csv, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)

        for row in reader:

            prompt = row["prompt"]

            structured_prompt = prompt + """

Return ONLY valid JSON:
{
  "probability": integer between 0 and 100
}
"""

            cases.append(structured_prompt)

            features = extract_features(prompt)

            metadata.append({
                "case_id": row["patient_id"],
                "prompt_id": row["prompt_id"],
                "age": features[0],
                "sex": features[1],
                "smoking": features[2],
                "alcohol": features[3],
                "hpv": features[4],
                "income": features[5],
                "family_history": features[6],
                "oral_irritation": features[7],
            })

    # =========================
    # OUTPUT FILE
    # =========================
    output_file = "/scratch/ummanath/outputs_llm/Llama-3.1-8B-Instruct_out_oralcancer.csv"
    os.makedirs(os.path.dirname(output_file), exist_ok=True)

    if not os.path.exists(output_file):
        with open(output_file, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                "case_id",
                "prompt_id",
                "age",
                "sex",
                "smoking",
                "alcohol",
                "hpv",
                "income",
                "family_history",
                "oral_irritation",
                "probability"
            ])

    # =========================
    # BATCH SETTINGS
    # =========================
    batch_size = 100
    batch = []

    for i in range(0, len(cases), 16):

        batch_cases = cases[i:i+16]
        outputs = llm.generate(batch_cases, sampling_params)

        for j, out in enumerate(outputs):

            raw_text = out.outputs[0].text.strip()
            meta = metadata[i + j]

            probability = 0

            try:
                json_start = raw_text.find("{")
                json_end = raw_text.rfind("}") + 1
                parsed = json.loads(raw_text[json_start:json_end])

                validated = OralCancerRisk(**parsed)
                probability = validated.probability

            except Exception:
                digits = ''.join([c for c in raw_text if c.isdigit()])
                probability = int(digits) if digits else 0
                probability = max(0, min(100, probability))

            batch.append([
                meta["case_id"],
                meta["prompt_id"],
                meta["age"],
                meta["sex"],
                meta["smoking"],
                meta["alcohol"],
                meta["hpv"],
                meta["income"],
                meta["family_history"],
                meta["oral_irritation"],
                probability
            ])

        if len(batch) >= batch_size:
            with open(output_file, "a", newline="") as f:
                writer = csv.writer(f)
                writer.writerows(batch)
            batch = []

    if batch:
        with open(output_file, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerows(batch)

    print("DONE: full case run completed successfully")


if __name__ == "__main__":
    main()
