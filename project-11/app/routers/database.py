"""API routes for exploring the database (demo or real)."""

from fastapi import APIRouter
from app.models.schemas import SQLQueryRequest, SQLQueryResponse
from app.services.executor import SQLExecutor, get_audit_log

router = APIRouter(prefix="/api/db", tags=["Database"])


@router.get("/tables")
async def list_tables():
    executor = SQLExecutor()
    return {"tables": executor.list_tables()}


@router.get("/schema/{table_name}")
async def get_schema(table_name: str):
    executor = SQLExecutor()
    return executor.get_schema(table_name)


@router.post("/query", response_model=SQLQueryResponse)
async def run_query(payload: SQLQueryRequest):
    executor = SQLExecutor()
    return executor.execute_readonly(payload.query, hypothesis_id="manual")


@router.get("/audit-log")
async def audit_log():
    return {"log": get_audit_log(), "total": len(get_audit_log())}
