"""UC function DDL and backend SQL generation (no Spark needed)."""

import pytest

from carecoord.backends import Backend
from carecoord.uc_functions import FUNCTION_NAMES, function_ddl


def test_ddl_covers_all_functions():
    ddl = function_ddl("main", "care")
    assert list(ddl) == FUNCTION_NAMES
    for name, sql in ddl.items():
        assert sql.strip().startswith(f"CREATE OR REPLACE FUNCTION `main`.`care`.`{name}`(")
        assert "RETURNS TABLE" in sql and "COMMENT" in sql


def test_patient_scoped_functions_filter_on_parameter():
    ddl = function_ddl("main", "care")
    for name in ("get_patient_profile", "get_recent_labs", "get_active_medications", "get_upcoming_appointments"):
        assert "patient_id = p_patient_id" in ddl[name]
    assert "status = 'open'" in ddl["find_open_slots"]


def test_identifiers_validated():
    with pytest.raises(ValueError):
        function_ddl("main", "care; DROP TABLE x")
    with pytest.raises(ValueError):
        Backend("main`", "care").fq("t")


def test_function_sql_uses_parameter_markers():
    b = Backend("main", "care")
    sql = b.function_sql("find_open_slots", {"p_specialty": "x'; DROP", "p_from_date": "2026-12-14"}, {"p_from_date": "DATE"})
    assert sql == "SELECT * FROM `main`.`care`.`find_open_slots`(:p_specialty, CAST(:p_from_date AS DATE))"
    assert "DROP" not in sql


def test_book_sql_guards_double_booking():
    sql = Backend("main", "care").book_sql()
    assert "WHERE slot_id = :slot_id AND status = 'open'" in sql
    assert ":patient_id" in sql
