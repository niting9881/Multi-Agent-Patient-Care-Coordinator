"""Synthetic care-coordination data: patients, providers, appointment slots, medications, labs,
health plans, benefits, drug interactions, and documents (drug labels, plan summaries).

Three scripted patients (P0001-P0003) give deterministic answers for evaluation; the rest are
random but reproducible per seed. All people and values are fictional. Drug text is a simplified,
educational paraphrase of public labeling and must not be used for clinical decisions.
"""

import random
from datetime import date, datetime, time, timedelta
from typing import Dict, List

BASE_DATE = date(2026, 12, 14)  # Monday; first bookable day

PROVIDERS = [
    ("PR01", "Dr. Sarah Chen", "Cardiology"),
    ("PR02", "Dr. Michael Osei", "Endocrinology"),
    ("PR03", "Dr. Emily Novak", "Primary Care"),
    ("PR04", "Dr. Raj Patel", "Primary Care"),
    ("PR05", "Dr. Laura Kim", "Dermatology"),
    ("PR06", "Alex Rivera, DPT", "Physical Therapy"),
    ("PR07", "Dr. Tom Becker", "Orthopedics"),
]
SPECIALTIES = sorted({p[2] for p in PROVIDERS})
SLOT_TIMES = [time(9, 0), time(10, 30), time(14, 0), time(15, 30)]

PLANS = [
    ("GOLD", "Evergreen Gold PPO", 500, 3000),
    ("SILVER", "Evergreen Silver HMO", 1500, 6000),
    ("BRONZE", "Evergreen Bronze HDHP", 4000, 8000),
]

# plan_id, service_category, in_network_cost, prior_auth_required, referral_required, visit_limit, notes
BENEFITS = [
    ("GOLD", "Primary care visit", "$20 copay", False, False, None, "Preventive visits covered at no cost."),
    ("GOLD", "Specialist visit", "$40 copay", False, False, None, "No referral needed."),
    ("GOLD", "Physical therapy", "$30 copay", False, False, 30, "30 visits per calendar year."),
    ("GOLD", "MRI/CT imaging", "20% coinsurance after deductible", True, False, None, "Prior authorization required."),
    ("GOLD", "Generic drugs", "$10 copay (30-day supply)", False, False, None, ""),
    ("GOLD", "Specialty drugs", "20% coinsurance up to $250 per fill", True, False, None, "Must use the specialty pharmacy."),
    ("GOLD", "Telehealth", "$0", False, False, None, "Through the Evergreen virtual care app."),
    ("GOLD", "Emergency room", "$250 copay, waived if admitted", False, False, None, ""),
    ("GOLD", "Out-of-network care", "40% coinsurance after deductible", False, False, None, ""),
    ("SILVER", "Primary care visit", "$30 copay", False, False, None, "Preventive visits covered at no cost."),
    ("SILVER", "Specialist visit", "$60 copay", False, True, None, "Referral from your PCP required."),
    ("SILVER", "Physical therapy", "$40 copay", True, True, 20, "20 visits per year; prior authorization after visit 12."),
    ("SILVER", "MRI/CT imaging", "30% coinsurance after deductible", True, True, None, ""),
    ("SILVER", "Generic drugs", "$15 copay (30-day supply)", False, False, None, ""),
    ("SILVER", "Specialty drugs", "30% coinsurance", True, False, None, ""),
    ("SILVER", "Telehealth", "$10 copay", False, False, None, ""),
    ("SILVER", "Emergency room", "$350 copay", False, False, None, ""),
    ("SILVER", "Out-of-network care", "Not covered except emergencies", False, False, None, ""),
    ("BRONZE", "Primary care visit", "Deductible, then 30% coinsurance", False, False, None, "Preventive visits covered at no cost."),
    ("BRONZE", "Specialist visit", "Deductible, then 30% coinsurance", False, False, None, ""),
    ("BRONZE", "Physical therapy", "Deductible, then 30% coinsurance", False, False, 20, "20 visits per year."),
    ("BRONZE", "MRI/CT imaging", "Deductible, then 40% coinsurance", True, False, None, ""),
    ("BRONZE", "Generic drugs", "Deductible, then $10 copay", False, False, None, ""),
    ("BRONZE", "Specialty drugs", "Deductible, then 40% coinsurance", True, False, None, ""),
    ("BRONZE", "Telehealth", "$25 before deductible", False, False, None, ""),
    ("BRONZE", "Emergency room", "Deductible, then 40% coinsurance", False, False, None, ""),
    ("BRONZE", "Out-of-network care", "Not covered except emergencies", False, False, None, "HSA eligible plan."),
]

# drug_a, drug_b, severity, description (lower-case drug names)
DRUG_INTERACTIONS = [
    ("warfarin", "ibuprofen", "major", "NSAIDs increase bleeding risk with warfarin."),
    ("warfarin", "naproxen", "major", "NSAIDs increase bleeding risk with warfarin."),
    ("warfarin", "aspirin", "major", "Additive bleeding risk."),
    ("warfarin", "amiodarone", "major", "Amiodarone raises warfarin levels and INR."),
    ("warfarin", "fluconazole", "major", "Fluconazole raises warfarin levels and INR."),
    ("sertraline", "tramadol", "major", "Risk of serotonin syndrome and seizures."),
    ("simvastatin", "clarithromycin", "major", "Raises statin levels; risk of muscle injury."),
    ("lisinopril", "spironolactone", "moderate", "Risk of high potassium."),
    ("lisinopril", "ibuprofen", "moderate", "NSAIDs can reduce blood-pressure effect and affect kidney function."),
    ("metformin", "iodinated contrast", "moderate", "Metformin may be paused around contrast imaging."),
    ("levothyroxine", "calcium carbonate", "moderate", "Calcium reduces levothyroxine absorption; separate by 4 hours."),
    ("clopidogrel", "omeprazole", "moderate", "Omeprazole can reduce clopidogrel effect."),
    ("atorvastatin", "grapefruit juice", "minor", "Large amounts can raise statin levels."),
]

DRUG_LABELS = {
    "warfarin": (
        "Uses: Warfarin is an anticoagulant used to prevent and treat blood clots, for example in atrial fibrillation.\n\n"
        "How to take: Take once daily at the same time. Your dose is adjusted based on the INR blood test; the usual "
        "target INR for atrial fibrillation is 2.0 to 3.0.\n\n"
        "Missed dose: Take it as soon as you remember on the same day. Do not take two doses on the next day.\n\n"
        "Common side effects: Bruising and minor bleeding of the gums or nose.\n\n"
        "Serious warnings: Seek care for black or bloody stools, vomiting blood, severe headache, or bleeding that will "
        "not stop. Avoid NSAIDs such as ibuprofen or naproxen unless your clinician approves; acetaminophen is usually "
        "preferred for pain. Keep vitamin K intake (leafy greens) consistent."
    ),
    "metoprolol": (
        "Uses: Metoprolol is a beta blocker for high blood pressure, angina and heart-rate control.\n\n"
        "How to take: Take with or right after a meal. Do not stop suddenly; stopping abruptly can worsen chest pain.\n\n"
        "Missed dose: Take it when you remember unless the next dose is within 4 hours.\n\n"
        "Common side effects: Tiredness, dizziness, slow heart rate, cold hands."
    ),
    "lisinopril": (
        "Uses: Lisinopril is an ACE inhibitor for high blood pressure and heart failure.\n\n"
        "How to take: Once daily, with or without food.\n\n"
        "Common side effects: Dry cough, dizziness, high potassium.\n\n"
        "Serious warnings: Get emergency help for swelling of the face, lips or tongue. Avoid potassium supplements "
        "unless prescribed."
    ),
    "metformin": (
        "Uses: Metformin lowers blood sugar in type 2 diabetes.\n\n"
        "How to take: Take with meals to reduce stomach upset.\n\n"
        "Missed dose: Skip the missed dose if it is almost time for the next one; do not double up.\n\n"
        "Common side effects: Nausea, diarrhea and stomach upset, usually improving after a few weeks.\n\n"
        "Serious warnings: Rarely causes lactic acidosis. It may be paused before imaging with iodinated contrast."
    ),
    "atorvastatin": (
        "Uses: Atorvastatin lowers LDL cholesterol and cardiovascular risk.\n\n"
        "How to take: Once daily, any time of day.\n\n"
        "Common side effects: Muscle aches, joint pain, diarrhea.\n\n"
        "Serious warnings: Report unexplained muscle pain or weakness, especially with fever or dark urine."
    ),
    "sertraline": (
        "Uses: Sertraline is an SSRI antidepressant for depression and anxiety disorders.\n\n"
        "How to take: Once daily; full effect may take 4 to 6 weeks. Do not stop suddenly.\n\n"
        "Common side effects: Nausea, sleep changes, sexual side effects.\n\n"
        "Serious warnings: Combining with tramadol or other serotonergic drugs can cause serotonin syndrome."
    ),
    "levothyroxine": (
        "Uses: Levothyroxine replaces thyroid hormone in hypothyroidism.\n\n"
        "How to take: On an empty stomach, 30 to 60 minutes before breakfast. Separate calcium or iron supplements "
        "by at least 4 hours.\n\n"
        "Missed dose: Take it as soon as you remember; do not take two doses at once.\n\n"
        "Common side effects: Usually none at the right dose; too much can cause palpitations or insomnia."
    ),
    "albuterol": (
        "Uses: Albuterol is a rescue inhaler that relieves asthma or COPD symptoms quickly.\n\n"
        "How to take: 1 to 2 puffs every 4 to 6 hours as needed.\n\n"
        "Common side effects: Shakiness, fast heartbeat, nervousness.\n\n"
        "Serious warnings: Needing it more than twice a week may mean asthma is not well controlled."
    ),
    "ibuprofen": (
        "Uses: Ibuprofen is an NSAID for pain, fever and inflammation.\n\n"
        "How to take: With food, at the lowest effective dose.\n\n"
        "Serious warnings: Increases bleeding risk, especially with anticoagulants such as warfarin. Can raise blood "
        "pressure and affect kidney function."
    ),
    "amoxicillin": (
        "Uses: Amoxicillin is a penicillin antibiotic for bacterial infections.\n\n"
        "How to take: Finish the full course even if you feel better.\n\n"
        "Common side effects: Diarrhea, nausea, rash.\n\n"
        "Serious warnings: Do not take if you are allergic to penicillin. Get emergency help for hives or trouble breathing."
    ),
}

PLAN_POLICY_TEXT = {
    "GOLD": (
        "Evergreen Gold PPO - Summary of Benefits 2027.\n\n"
        "Deductible: $500 per person. Out-of-pocket maximum: $3,000 per person.\n\n"
        "Referrals: You do not need a referral to see a specialist.\n\n"
        "Prior authorization: MRI, CT and PET scans and specialty drugs require prior authorization. Your provider "
        "submits the request; decisions are made within 72 hours for urgent and 7 days for standard requests.\n\n"
        "Telehealth: Virtual visits through the Evergreen app cost $0.\n\n"
        "Appeals: You can appeal a denied claim within 180 days. Call member services at 1-800-555-0100."
    ),
    "SILVER": (
        "Evergreen Silver HMO - Summary of Benefits 2027.\n\n"
        "Deductible: $1,500 per person. Out-of-pocket maximum: $6,000 per person.\n\n"
        "Referrals: You must choose a primary care provider (PCP). A referral from your PCP is required before "
        "seeing a specialist or starting physical therapy.\n\n"
        "Prior authorization: Imaging, physical therapy after 12 visits and specialty drugs require prior "
        "authorization.\n\n"
        "Out-of-network: Not covered except for emergencies.\n\n"
        "Appeals: You can appeal a denied claim within 180 days. Call member services at 1-800-555-0100."
    ),
    "BRONZE": (
        "Evergreen Bronze HDHP - Summary of Benefits 2027.\n\n"
        "This is a high-deductible health plan that is eligible for a Health Savings Account (HSA).\n\n"
        "Deductible: $4,000 per person. Out-of-pocket maximum: $8,000 per person.\n\n"
        "Preventive care is covered at no cost before the deductible. Most other services are paid by you until the "
        "deductible is met, then coinsurance applies.\n\n"
        "Telehealth visits cost $25 even before the deductible.\n\n"
        "Appeals: You can appeal a denied claim within 180 days. Call member services at 1-800-555-0100."
    ),
}

SCRIPTED_PATIENTS = [
    {
        "patient_id": "P0001", "first_name": "Maria", "last_name": "Lopez", "dob": "1956-04-12", "sex": "F",
        "plan_id": "GOLD", "pcp_provider_id": "PR03", "conditions": "atrial fibrillation; hypertension",
        "meds": [("warfarin", "5 mg", "once daily"), ("metoprolol", "25 mg", "twice daily"), ("lisinopril", "10 mg", "once daily")],
        "labs": [("INR", 3.4, "ratio", 2.0, 3.0, "2026-12-08"), ("Potassium", 4.6, "mmol/L", 3.5, 5.1, "2026-12-08"),
                 ("Creatinine", 1.1, "mg/dL", 0.6, 1.2, "2026-12-08")],
        "appointment": ("PR01", date(2026, 12, 18), time(10, 30), "INR and blood pressure follow-up"),
    },
    {
        "patient_id": "P0002", "first_name": "James", "last_name": "Carter", "dob": "1970-09-30", "sex": "M",
        "plan_id": "SILVER", "pcp_provider_id": "PR04", "conditions": "type 2 diabetes; hyperlipidemia; depression",
        "meds": [("metformin", "1000 mg", "twice daily"), ("atorvastatin", "40 mg", "once nightly"), ("sertraline", "50 mg", "once daily")],
        "labs": [("HbA1c", 8.1, "%", 4.0, 5.6, "2026-11-30"), ("LDL cholesterol", 128.0, "mg/dL", 0.0, 99.0, "2026-11-30"),
                 ("eGFR", 78.0, "mL/min/1.73m2", 60.0, 120.0, "2026-11-30")],
        "appointment": ("PR02", date(2026, 12, 22), time(9, 0), "Diabetes management"),
    },
    {
        "patient_id": "P0003", "first_name": "Aisha", "last_name": "Khan", "dob": "1988-02-17", "sex": "F",
        "plan_id": "BRONZE", "pcp_provider_id": "PR03", "conditions": "hypothyroidism; asthma",
        "meds": [("levothyroxine", "75 mcg", "once daily before breakfast"), ("albuterol", "90 mcg/puff", "as needed")],
        "labs": [("TSH", 6.2, "mIU/L", 0.4, 4.0, "2026-12-01"), ("Free T4", 0.9, "ng/dL", 0.8, 1.8, "2026-12-01")],
        "appointment": None,
    },
]

FIRST = ["Liam", "Olivia", "Noah", "Emma", "Ava", "Ethan", "Sofia", "Mason", "Mia", "Lucas", "Zoe", "Omar", "Priya", "Chen", "Grace"]
LAST = ["Smith", "Nguyen", "Brown", "Garcia", "Wilson", "Martin", "Lee", "Walker", "Hall", "Young", "King", "Wright", "Scott"]
CONDITION_MEDS = {
    "hypertension": [("lisinopril", "20 mg", "once daily")],
    "type 2 diabetes": [("metformin", "500 mg", "twice daily")],
    "hyperlipidemia": [("atorvastatin", "20 mg", "once daily")],
    "asthma": [("albuterol", "90 mcg/puff", "as needed")],
    "hypothyroidism": [("levothyroxine", "50 mcg", "once daily before breakfast")],
    "depression": [("sertraline", "100 mg", "once daily")],
}
CONDITION_LABS = {
    "hypertension": ("Potassium", 3.5, 5.1, "mmol/L"),
    "type 2 diabetes": ("HbA1c", 4.0, 5.6, "%"),
    "hyperlipidemia": ("LDL cholesterol", 0.0, 99.0, "mg/dL"),
    "asthma": ("Eosinophils", 0.0, 0.5, "10^9/L"),
    "hypothyroidism": ("TSH", 0.4, 4.0, "mIU/L"),
    "depression": ("Sodium", 135.0, 145.0, "mmol/L"),
}


# Delta table schemas (column order matters for typed_rows)
TABLE_SCHEMAS = {
    "patients": "patient_id STRING, first_name STRING, last_name STRING, dob STRING, sex STRING, plan_id STRING, pcp_provider_id STRING, conditions STRING",
    "providers": "provider_id STRING, provider_name STRING, specialty STRING",
    "appointments": "slot_id STRING, provider_id STRING, provider_name STRING, specialty STRING, start_time TIMESTAMP, status STRING, patient_id STRING, reason STRING",
    "medications": "patient_id STRING, drug_name STRING, dose STRING, frequency STRING, status STRING",
    "lab_results": "patient_id STRING, test_name STRING, value DOUBLE, unit STRING, ref_low DOUBLE, ref_high DOUBLE, flag STRING, collected_date DATE",
    "plans": "plan_id STRING, plan_name STRING, deductible INT, oop_max INT",
    "benefits": "plan_id STRING, service_category STRING, in_network_cost STRING, prior_auth_required BOOLEAN, referral_required BOOLEAN, visit_limit INT, notes STRING",
    "drug_interactions": "drug_a STRING, drug_b STRING, severity STRING, description STRING",
    "documents": "doc_id STRING, doc_type STRING, title STRING, plan_id STRING, text STRING",
}


def typed_rows(table: str, rows: List[dict]) -> List[tuple]:
    """Convert dict rows to tuples in schema order, parsing ISO strings for DATE/TIMESTAMP columns."""
    cols = [c.strip().split(" ") for c in TABLE_SCHEMAS[table].split(",")]
    out = []
    for r in rows:
        vals = []
        for name, typ in cols:
            v = r.get(name)
            if v is not None and typ == "TIMESTAMP":
                v = datetime.fromisoformat(v)
            elif v is not None and typ == "DATE":
                v = date.fromisoformat(v)
            vals.append(v)
        out.append(tuple(vals))
    return out


def _flag(value: float, low: float, high: float) -> str:
    return "H" if value > high else "L" if value < low else "N"


def _slot_id(provider_id: str, d: date, t: time) -> str:
    return f"S-{provider_id}-{d:%Y%m%d}-{t:%H%M}"


def generate(n_patients: int = 40, seed: int = 11, base_date: date = BASE_DATE, days: int = 21) -> Dict[str, List[dict]]:
    """Return all tables as lists of dicts (deterministic per seed)."""
    if n_patients < len(SCRIPTED_PATIENTS):
        raise ValueError(f"n_patients must be >= {len(SCRIPTED_PATIENTS)}")
    rng = random.Random(seed)
    patients, meds, labs = [], [], []
    for sp in SCRIPTED_PATIENTS:
        patients.append({k: sp[k] for k in ("patient_id", "first_name", "last_name", "dob", "sex", "plan_id", "pcp_provider_id", "conditions")})
        meds += [{"patient_id": sp["patient_id"], "drug_name": d, "dose": dose, "frequency": f, "status": "active"} for d, dose, f in sp["meds"]]
        labs += [{"patient_id": sp["patient_id"], "test_name": t, "value": v, "unit": u, "ref_low": lo, "ref_high": hi,
                  "flag": _flag(v, lo, hi), "collected_date": c} for t, v, u, lo, hi, c in sp["labs"]]
    for i in range(len(SCRIPTED_PATIENTS), n_patients):
        pid = f"P{i + 1:04d}"
        conds = rng.sample(sorted(CONDITION_MEDS), k=rng.randint(1, 3))
        patients.append({
            "patient_id": pid, "first_name": rng.choice(FIRST), "last_name": rng.choice(LAST),
            "dob": date(rng.randint(1940, 2003), rng.randint(1, 12), rng.randint(1, 28)).isoformat(),
            "sex": rng.choice("FM"), "plan_id": rng.choice(PLANS)[0], "pcp_provider_id": rng.choice(["PR03", "PR04"]),
            "conditions": "; ".join(conds),
        })
        for c in conds:
            meds += [{"patient_id": pid, "drug_name": d, "dose": dose, "frequency": f, "status": "active"} for d, dose, f in CONDITION_MEDS[c]]
            name, lo, hi, unit = CONDITION_LABS[c]
            v = round(rng.uniform(lo * 0.8 if lo else 0.0, hi * 1.4), 1)
            labs.append({"patient_id": pid, "test_name": name, "value": v, "unit": unit, "ref_low": lo, "ref_high": hi,
                         "flag": _flag(v, lo, hi), "collected_date": (base_date - timedelta(days=rng.randint(3, 60))).isoformat()})

    scripted_slots = {
        _slot_id(sp["appointment"][0], sp["appointment"][1], sp["appointment"][2]): (sp["patient_id"], sp["appointment"][3])
        for sp in SCRIPTED_PATIENTS if sp["appointment"]
    }
    random_pids = [p["patient_id"] for p in patients[len(SCRIPTED_PATIENTS):]]
    appointments = []
    for pid_, pname, spec in PROVIDERS:
        for d in (base_date + timedelta(days=k) for k in range(days)):
            if d.weekday() >= 5:
                continue
            for t in SLOT_TIMES:
                sid = _slot_id(pid_, d, t)
                if sid in scripted_slots:
                    patient_id, reason = scripted_slots[sid]
                elif random_pids and rng.random() < 0.5:
                    patient_id, reason = rng.choice(random_pids), "Follow-up visit"
                else:
                    patient_id, reason = None, None
                appointments.append({
                    "slot_id": sid, "provider_id": pid_, "provider_name": pname, "specialty": spec,
                    "start_time": datetime.combine(d, t).isoformat(), "status": "booked" if patient_id else "open",
                    "patient_id": patient_id, "reason": reason,
                })

    return {
        "patients": patients,
        "providers": [{"provider_id": a, "provider_name": b, "specialty": c} for a, b, c in PROVIDERS],
        "appointments": appointments,
        "medications": meds,
        "lab_results": labs,
        "plans": [{"plan_id": a, "plan_name": b, "deductible": c, "oop_max": d} for a, b, c, d in PLANS],
        "benefits": [{"plan_id": a, "service_category": b, "in_network_cost": c, "prior_auth_required": d,
                      "referral_required": e, "visit_limit": f, "notes": g} for a, b, c, d, e, f, g in BENEFITS],
        "drug_interactions": [{"drug_a": a, "drug_b": b, "severity": c, "description": d} for a, b, c, d in DRUG_INTERACTIONS],
        "documents": [{"doc_id": f"DRUG-{k.upper()}", "doc_type": "drug_label", "title": f"{k.title()} patient information",
                       "plan_id": None, "text": v} for k, v in DRUG_LABELS.items()]
                     + [{"doc_id": f"PLAN-{k}", "doc_type": "plan_document", "title": f"{dict((p[0], p[1]) for p in PLANS)[k]} summary",
                         "plan_id": k, "text": v} for k, v in PLAN_POLICY_TEXT.items()],
    }
