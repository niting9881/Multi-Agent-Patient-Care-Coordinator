"""Unity Catalog SQL table functions used as governed agent tools.

Functions are the only data access path for the agents: they expose a narrow, documented
interface, are permissioned with ``GRANT EXECUTE``, and show up in lineage. Patient-scoped
functions take the patient id as a parameter; the Python tool layer always fills it from the
authenticated session, never from the model.
"""

import re
from typing import Dict

FUNCTION_NAMES = [
    "get_patient_profile",
    "get_recent_labs",
    "get_active_medications",
    "check_drug_interactions",
    "get_upcoming_appointments",
    "find_open_slots",
    "get_plan_benefits",
]


def _ident(*parts: str) -> str:
    for p in parts:
        if not re.fullmatch(r"[A-Za-z0-9_]+", p or ""):
            raise ValueError(f"Invalid identifier: {p!r}")
    return ".".join(f"`{p}`" for p in parts)


def function_ddl(catalog: str, schema: str) -> Dict[str, str]:
    """CREATE OR REPLACE FUNCTION statements keyed by function name."""
    t = lambda name: _ident(catalog, schema, name)  # noqa: E731
    return {
        "get_patient_profile": f"""
CREATE OR REPLACE FUNCTION {t('get_patient_profile')}(p_patient_id STRING)
RETURNS TABLE (patient_id STRING, full_name STRING, dob STRING, conditions STRING, plan_id STRING, plan_name STRING, pcp_name STRING)
COMMENT 'Demographics, conditions, health plan and primary care provider for one patient.'
RETURN SELECT p.patient_id, concat(p.first_name, ' ', p.last_name), p.dob, p.conditions, p.plan_id, pl.plan_name, pr.provider_name
  FROM {t('patients')} p
  LEFT JOIN {t('plans')} pl ON p.plan_id = pl.plan_id
  LEFT JOIN {t('providers')} pr ON p.pcp_provider_id = pr.provider_id
  WHERE p.patient_id = p_patient_id""",
        "get_recent_labs": f"""
CREATE OR REPLACE FUNCTION {t('get_recent_labs')}(p_patient_id STRING)
RETURNS TABLE (test_name STRING, value DOUBLE, unit STRING, ref_low DOUBLE, ref_high DOUBLE, flag STRING, collected_date DATE)
COMMENT 'Most recent lab results (up to 20) for one patient, with reference range and H/L/N flag.'
RETURN SELECT test_name, value, unit, ref_low, ref_high, flag, collected_date
  FROM {t('lab_results')} WHERE patient_id = p_patient_id
  ORDER BY collected_date DESC LIMIT 20""",
        "get_active_medications": f"""
CREATE OR REPLACE FUNCTION {t('get_active_medications')}(p_patient_id STRING)
RETURNS TABLE (drug_name STRING, dose STRING, frequency STRING)
COMMENT 'Active medication list for one patient.'
RETURN SELECT drug_name, dose, frequency FROM {t('medications')}
  WHERE patient_id = p_patient_id AND status = 'active'""",
        "check_drug_interactions": f"""
CREATE OR REPLACE FUNCTION {t('check_drug_interactions')}(p_drugs STRING)
RETURNS TABLE (drug_a STRING, drug_b STRING, severity STRING, description STRING)
COMMENT 'Known interactions among a comma-separated list of drug names (case-insensitive).'
RETURN SELECT i.drug_a, i.drug_b, i.severity, i.description
  FROM {t('drug_interactions')} i
  WHERE array_contains(transform(split(lower(p_drugs), ','), x -> trim(x)), i.drug_a)
    AND array_contains(transform(split(lower(p_drugs), ','), x -> trim(x)), i.drug_b)""",
        "get_upcoming_appointments": f"""
CREATE OR REPLACE FUNCTION {t('get_upcoming_appointments')}(p_patient_id STRING)
RETURNS TABLE (slot_id STRING, provider_name STRING, specialty STRING, start_time TIMESTAMP, reason STRING)
COMMENT 'Booked future appointments for one patient.'
RETURN SELECT slot_id, provider_name, specialty, start_time, reason FROM {t('appointments')}
  WHERE patient_id = p_patient_id AND status = 'booked' AND start_time >= current_date()
  ORDER BY start_time""",
        "find_open_slots": f"""
CREATE OR REPLACE FUNCTION {t('find_open_slots')}(p_specialty STRING, p_from_date DATE)
RETURNS TABLE (slot_id STRING, provider_name STRING, specialty STRING, start_time TIMESTAMP)
COMMENT 'Earliest 6 open appointment slots for a specialty on or after a date.'
RETURN SELECT slot_id, provider_name, specialty, start_time FROM {t('appointments')}
  WHERE lower(specialty) = lower(p_specialty) AND status = 'open' AND start_time >= p_from_date
  ORDER BY start_time LIMIT 6""",
        "get_plan_benefits": f"""
CREATE OR REPLACE FUNCTION {t('get_plan_benefits')}(p_plan_id STRING, p_service_category STRING)
RETURNS TABLE (plan_name STRING, service_category STRING, in_network_cost STRING, prior_auth_required BOOLEAN,
               referral_required BOOLEAN, visit_limit INT, notes STRING)
COMMENT 'Benefit rows for a plan; service category matched by case-insensitive substring (empty string = all).'
RETURN SELECT pl.plan_name, b.service_category, b.in_network_cost, b.prior_auth_required, b.referral_required,
              b.visit_limit, b.notes
  FROM {t('benefits')} b JOIN {t('plans')} pl ON b.plan_id = pl.plan_id
  WHERE b.plan_id = p_plan_id
    AND lower(b.service_category) LIKE concat('%', lower(coalesce(p_service_category, '')), '%')""",
    }
