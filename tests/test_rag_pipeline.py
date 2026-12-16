"""
Comprehensive test suite for Phase 3: AST-Aware, Repository-Aware Code RAG & Retrieval Quality Layer.

Covers all 20 requirements from Step 11:
1. AST extraction
2. Function extraction
3. Class extraction
4. Nested method extraction
5. Import extraction
6. Line range metadata
7. Source hash
8. Syntax-error file handling
9. FAISS metadata preservation
10. Relevant retrieval
11. Irrelevant retrieval
12. Retrieval evaluator
13. Insufficient context
14. Query rewriting
15. Maximum retrieval attempts
16. Planner evidence integration
17. Developer structured context
18. RAG telemetry
19. Existing RAG backward compatibility
20. Existing HITL / QA / approval integrity
"""

import ast
import hashlib
from unittest.mock import MagicMock, patch

import pytest
from langchain_core.documents import Document
from langchain_core.embeddings import FakeEmbeddings

from backend.indexer.ast_chunker import (
    chunk_file_with_error,
    chunk_python_code,
    compute_sha256,
    extract_imports,
)
from backend.indexer.models import CodeChunk
from backend.rag.evaluator import (
    MAX_RETRIEVAL_ATTEMPTS,
    QueryRewriter,
    RetrievalEvaluator,
)
from backend.rag.indexer import build_project_index, get_vector_store_path
from backend.rag.retriever import (
    load_project_index,
    retrieve_project_context,
    retrieve_structured_context,
)
from backend.schemas.planning import ExecutionPlan, PlanStep
from backend.schemas.rag import (
    RAGTelemetry,
    RetrievalEvaluationStatus,
)


# ---------------------------------------------------------------------------
# 1-7: AST & Metadata Extraction Tests
# ---------------------------------------------------------------------------


def test_ast_extraction():
    """Verify AST extraction processes valid python source without errors."""
    code = "x = 1\ny = 2\n"
    chunks = chunk_python_code(code, "sample.py")
    assert isinstance(chunks, list)


def test_function_extraction():
    """Verify module-level functions are correctly extracted as 'function' symbols."""
    code = """
def calculate_tax(amount, rate):
    \"\"\"Calculates tax on an amount.\"\"\"
    return amount * rate
"""
    chunks = chunk_python_code(code, "billing/tax.py")
    assert len(chunks) == 1
    chunk = chunks[0]
    assert chunk.symbol_name == "calculate_tax"
    assert chunk.chunk_type == "function"
    assert chunk.symbol_type == "function"
    assert chunk.function_name == "calculate_tax"
    assert chunk.class_name is None
    assert chunk.parent_symbol is None
    assert "return amount * rate" in chunk.content


def test_class_extraction():
    """Verify classes are correctly extracted with 'class' symbol_type."""
    code = """
class TokenManager:
    \"\"\"Manages user session tokens.\"\"\"
    def __init__(self):
        self.tokens = {}
"""
    chunks = chunk_python_code(code, "auth/token.py")
    class_chunks = [c for c in chunks if c.chunk_type == "class"]
    assert len(class_chunks) == 1
    cls_chunk = class_chunks[0]
    assert cls_chunk.symbol_name == "TokenManager"
    assert cls_chunk.symbol_type == "class"
    assert cls_chunk.class_name == "TokenManager"
    assert cls_chunk.parent_symbol is None


def test_nested_method_extraction():
    """Verify nested methods within a class retain their class_name and parent_symbol."""
    code = """
class AuthService:
    def validate_token(self, token: str) -> bool:
        return len(token) == 32
"""
    chunks = chunk_python_code(code, "auth/service.py")
    method_chunks = [c for c in chunks if c.symbol_name == "AuthService.validate_token"]
    assert len(method_chunks) == 1
    m = method_chunks[0]
    assert m.chunk_type == "function"
    assert m.symbol_type == "method"
    assert m.class_name == "AuthService"
    assert m.function_name == "validate_token"
    assert m.parent_symbol == "AuthService"
    assert m.module == "auth.service"


def test_import_extraction():
    """Verify standard, aliased, and relative imports are extracted."""
    code = """
import os
import sys as system
from pathlib import Path
from ..utils import helper as h
"""
    tree = ast.parse(code)
    imports = extract_imports(tree)
    assert "import os" in imports
    assert "import sys as system" in imports
    assert "from pathlib import Path" in imports
    assert "from ..utils import helper as h" in imports


def test_line_range_metadata():
    """Verify start_line and end_line accurately reflect code location including decorators."""
    code = """@router.get('/health')
@limiter.limit('100/minute')
def health_check():
    return {'status': 'ok'}
"""
    chunks = chunk_python_code(code, "api/health.py")
    assert len(chunks) == 1
    c = chunks[0]
    assert c.start_line == 1
    assert c.end_line == 4
    assert len(c.decorators) == 2


def test_source_hash():
    """Verify SHA-256 source hash is computed and matches content fingerprint."""
    content = "def sample(): pass"
    expected_hash = hashlib.sha256(content.encode("utf-8")).hexdigest()
    assert compute_sha256(content) == expected_hash

    chunks = chunk_python_code(content, "test.py")
    assert len(chunks) == 1
    assert chunks[0].source_hash == expected_hash


# ---------------------------------------------------------------------------
# 8-9: Resilience & FAISS Metadata Preservation
# ---------------------------------------------------------------------------


def test_syntax_error_file_handling(tmp_path):
    """Verify syntax-error files fallback to line chunks and record an IndexingError."""
    broken_file = tmp_path / "broken.py"
    broken_file.write_text("class Broken:\n  def oops(\n", encoding="utf-8")

    chunks, err = chunk_file_with_error(str(broken_file), "broken.py")
    assert len(chunks) >= 1
    assert chunks[0].chunk_type == "fallback"
    assert err is not None
    assert err.error_type == "syntax_error"
    assert err.file_path == "broken.py"


def test_faiss_metadata_preservation(tmp_path):
    """Verify FAISS index retains file, symbol, line numbers, and score in retrieved views."""
    src_file = tmp_path / "service.py"
    src_file.write_text(
        "class OrderService:\n"
        "    def create_order(self, item, qty):\n"
        "        return {'item': item, 'qty': qty}\n",
        encoding="utf-8",
    )

    # Use FakeEmbeddings to avoid external API calls during vector test
    mock_embeddings = FakeEmbeddings(size=128)

    with patch("backend.rag.indexer.get_embeddings", return_value=mock_embeddings), \
         patch("backend.rag.retriever.get_embeddings", return_value=mock_embeddings):
        res = build_project_index(str(tmp_path), "test_proj_meta", organization_id="tenant-meta")
        assert res["chunks"] >= 1
        assert "tenant-meta" in res["index_path"]

        structured_views = retrieve_structured_context(
            "test_proj_meta", "create_order", k=2, organization_id="tenant-meta"
        )
        assert len(structured_views) > 0
        v = structured_views[0]
        assert v.file == "service.py"
        assert v.line_start >= 1
        assert v.line_end >= v.line_start
        assert isinstance(v.score, float)


def test_build_project_index_requires_organization_id(tmp_path):
    """A vector store can never be created without a tenant namespace."""
    (tmp_path / "a.py").write_text("x = 1\n", encoding="utf-8")
    mock_embeddings = FakeEmbeddings(size=128)
    with patch("backend.rag.indexer.get_embeddings", return_value=mock_embeddings):
        with pytest.raises((ValueError, TypeError)):
            build_project_index(str(tmp_path), "test_proj_no_org", organization_id=None)


def test_load_project_index_cannot_read_unnamespaced_store(tmp_path, monkeypatch):
    """Even if an old unnamespaced vector_store/<project_id> directory exists on
    disk, load_project_index must never read it - only the namespaced path."""
    monkeypatch.chdir(tmp_path)
    legacy_dir = tmp_path / "vector_store" / "legacy_proj"
    legacy_dir.mkdir(parents=True)
    (legacy_dir / "marker").write_text("stale unnamespaced index", encoding="utf-8")

    with pytest.raises(FileNotFoundError):
        load_project_index("legacy_proj", organization_id="tenant-real")


# ---------------------------------------------------------------------------
# 10-15: Retrieval Evaluation, Rewriting & Bounded Iteration
# ---------------------------------------------------------------------------


def test_relevant_retrieval():
    """Verify exact target file and symbol retrieval is classified as RELEVANT."""
    chunks = [
        CodeChunk(
            file_path="backend/auth/service.py",
            chunk_type="function",
            symbol_name="AuthService.validate_token",
            content="def validate_token(self, token): return True",
            start_line=10,
            end_line=20,
        )
    ]
    issue = "Fix token validation in backend/auth/service.py in AuthService.validate_token"
    evaluation = RetrievalEvaluator.evaluate(issue, "validate_token", chunks, scores=[0.95])

    assert evaluation.status == RetrievalEvaluationStatus.RELEVANT.value
    assert evaluation.confidence >= 0.85
    assert len(evaluation.relevant_documents) == 1
    assert len(evaluation.missing_context) == 0


def test_irrelevant_retrieval():
    """Verify unrelated retrieval is classified as INSUFFICIENT."""
    chunks = [
        CodeChunk(
            file_path="backend/ui/styles.css",
            chunk_type="fallback",
            symbol_name=None,
            content="body { color: red; }",
            start_line=1,
            end_line=5,
        )
    ]
    issue = "Fix database query in backend/database/connection.py with ConnectionPool"
    evaluation = RetrievalEvaluator.evaluate(issue, "ConnectionPool", chunks, scores=[0.1])

    assert evaluation.status == RetrievalEvaluationStatus.INSUFFICIENT.value
    assert evaluation.confidence <= 0.35
    assert len(evaluation.missing_context) > 0


def test_retrieval_evaluator_partial():
    """Verify partial matching yields PARTIAL status with calibrated confidence."""
    chunks = [
        CodeChunk(
            file_path="backend/database/connection.py",
            chunk_type="function",
            symbol_name="connect",
            content="def connect(): pass",
            start_line=1,
            end_line=2,
        )
    ]
    # Issue references connection.py AND ConnectionPool class
    issue = "Update backend/database/connection.py to implement ConnectionPool manager"
    evaluation = RetrievalEvaluator.evaluate(issue, "database connection", chunks, scores=[0.7])

    assert evaluation.status == RetrievalEvaluationStatus.PARTIAL.value
    assert 0.5 <= evaluation.confidence <= 0.85


def test_insufficient_context_empty_results():
    """Verify empty candidate list yields INSUFFICIENT status with 0.0 confidence."""
    evaluation = RetrievalEvaluator.evaluate("Fix critical bug in payment processing", "payment", [])
    assert evaluation.status == RetrievalEvaluationStatus.INSUFFICIENT.value
    assert evaluation.confidence == 0.0


def test_query_rewriting():
    """Verify QueryRewriter incorporates missing symbols and entity names."""
    issue = "Issue with TokenService.refresh_session raising ExpiredTokenError in auth_controller.py"
    current_query = "refresh session"

    rewritten = QueryRewriter.rewrite(issue, current_query, missing_context=["auth_controller.py"], attempt=1)
    assert rewritten is not None
    assert "TokenService" in rewritten or "auth_controller" in rewritten or "ExpiredTokenError" in rewritten


def test_maximum_retrieval_attempts():
    """Verify QueryRewriter halts after reaching MAX_RETRIEVAL_ATTEMPTS."""
    issue = "Some bug"
    rewritten = QueryRewriter.rewrite(issue, "query", attempt=MAX_RETRIEVAL_ATTEMPTS)
    assert rewritten is None  # Enforces bounded execution, never infinite loop


# ---------------------------------------------------------------------------
# 16-18: Planner, Developer Context & Telemetry Integration
# ---------------------------------------------------------------------------


def test_planner_evidence_integration():
    """Verify ExecutionPlan steps can reference concrete files, symbols, and tests."""
    step = PlanStep(
        step_number=1,
        action="Modify token validation logic",
        agent="developer",
        files=["backend/auth/service.py"],
        symbols=["AuthService.validate_token"],
        tests=["tests/test_auth.py"],
    )
    plan = ExecutionPlan(
        goal="Fix token validation",
        steps=[step],
        success_criteria="All auth tests pass",
    )

    assert len(plan.steps) == 1
    assert plan.steps[0].files == ["backend/auth/service.py"]
    assert plan.steps[0].symbols == ["AuthService.validate_token"]
    assert plan.steps[0].tests == ["tests/test_auth.py"]


def test_developer_structured_context():
    """Verify context categorizer separates implementation, tests, and configs."""
    from backend.graph.nodes import format_categorized_context

    chunks = [
        CodeChunk(
            file_path="src/service.py",
            chunk_type="function",
            symbol_name="serve",
            symbol_type="function",
            content="def serve(): pass",
            start_line=1,
            end_line=2,
            imports=["import os", "import sys"],
        ),
        CodeChunk(
            file_path="tests/test_service.py",
            chunk_type="function",
            symbol_name="test_serve",
            symbol_type="test",
            content="def test_serve(): assert True",
            start_line=1,
            end_line=2,
        ),
        CodeChunk(
            file_path="config.py",
            chunk_type="fallback",
            symbol_name=None,
            symbol_type="config",
            content="PORT = 8080",
            start_line=1,
            end_line=1,
        ),
    ]

    formatted = format_categorized_context(chunks)
    assert "[PRIMARY IMPLEMENTATION]" in formatted
    assert "[TESTS]" in formatted
    assert "[DEPENDENCIES]" in formatted
    assert "[CONFIGURATION]" in formatted
    assert "src/service.py" in formatted
    assert "tests/test_service.py" in formatted


def test_rag_telemetry():
    """Verify RAGTelemetry model validates all required telemetry attributes."""
    telemetry = RAGTelemetry(
        retrieval_query="Find database connection helper",
        retrieval_attempt=2,
        documents_retrieved=15,
        scores=[0.92, 0.88, 0.75],
        selected_documents=["db/conn.py", "db/pool.py"],
        evaluation_status="RELEVANT",
        evaluation_confidence=0.91,
        query_rewrite="database ConnectionPool conn",
        missing_context=[],
        retrieval_duration_seconds=0.145,
    )

    assert telemetry.retrieval_attempt == 2
    assert telemetry.evaluation_status == "RELEVANT"
    assert len(telemetry.scores) == 3
    assert telemetry.retrieval_duration_seconds > 0


# ---------------------------------------------------------------------------
# 19-20: Backward Compatibility & HITL/QA Integrity
# ---------------------------------------------------------------------------


def test_existing_rag_backward_compatibility():
    """Verify existing retrieve_project_context returns standard Documents unchanged."""
    mock_store = MagicMock()
    mock_doc = Document(page_content="def legacy(): pass", metadata={"source": "legacy.py"})
    mock_store.similarity_search.return_value = [mock_doc]

    with patch("backend.rag.retriever.load_project_index", return_value=mock_store):
        docs = retrieve_project_context("sample_proj", "legacy search", k=1, organization_id="tenant-legacy")
        assert len(docs) == 1
        assert docs[0].page_content == "def legacy(): pass"
        assert docs[0].metadata["source"] == "legacy.py"


def test_existing_hitl_qa_approval_integrity():
    """Verify Phase 1 QA and Phase 2 approval hashing remain intact and functional."""
    from backend.vcs.git_manager import GitWorkspaceManager
    from backend.qa.judge import StructuredQAJudge
    from backend.schemas.qa import QualityCheck, QualityCheckStatus

    # Diff integrity hash
    patch_code = "def secure_fn():\n    return 42\n"
    h1 = GitWorkspaceManager.compute_patch_hash(patch_code)
    h2 = GitWorkspaceManager.compute_patch_hash(patch_code)
    assert h1 == h2
    assert len(h1) == 64

    # QA Judge objective priority
    checks = [
        QualityCheck(name="ast", status=QualityCheckStatus.PASS.value),
        QualityCheck(name="pytest", status=QualityCheckStatus.FAIL.value, stderr_summary="AssertionError"),
    ]
    qa_res = StructuredQAJudge.evaluate(checks)
    assert qa_res.status == "FAIL"
    assert qa_res.failure_category == "TEST_FAILURE"


def test_knowledge_node_hydrates_missing_referenced_file_and_updates_evaluation(tmp_path):
    """When top-k retrieval returns PARTIAL missing an explicitly referenced file,
    knowledge_node rewrites the query and deterministically hydrates that file so
    rag_evaluation upgrades to RELEVANT."""
    from types import SimpleNamespace
    from backend.graph.nodes import knowledge_node
    from backend.schemas.knowledge import KnowledgeAnswer

    ws = tmp_path / "workspace" / "org-1" / "proj-1"
    (ws / "ledger").mkdir(parents=True)
    service_file = ws / "ledger" / "service.py"
    service_file.write_text("def transfer():\n    return True\n", encoding="utf-8")
    currency_file = ws / "ledger" / "currency.py"
    currency_file.write_text("def convert_amount(amount):\n    return amount\n", encoding="utf-8")

    service_chunk = CodeChunk(
        file_path="ledger/service.py",
        chunk_type="function",
        symbol_name="transfer",
        content="def transfer():\n    return True",
        start_line=1,
        end_line=2,
    )

    state = {
        "run_id": "run_rag_hydrate",
        "organization_id": "org-1",
        "project_id": "proj-1",
        "user_message": "Fix bug in ledger/currency.py and ledger/service.py",
    }

    fake_knowledge = KnowledgeAnswer(
        answer="Service uses transfer.",
        sources=["ledger/service.py"],
        sufficient_context=True,
    )

    with patch("backend.graph.nodes._resolve_project_path", return_value=ws), \
         patch("backend.graph.nodes.check_cancelled"), \
         patch("backend.graph.nodes.mark_activity"), \
         patch("backend.graph.nodes.answer_from_project", return_value=fake_knowledge), \
         patch(
             "backend.indexer.retriever.HybridRetriever.retrieve",
             return_value=[SimpleNamespace(chunk=service_chunk, score=0.9)],
         ):
        out = knowledge_node(state)

    retrieved_files = {c.file_path for c in out["repo_context"]}
    assert "ledger/service.py" in retrieved_files
    assert "ledger/currency.py" in retrieved_files
    assert out["rag_evaluation"].status == "RELEVANT"
    assert out["rag_evaluation"].confidence == 0.92
    assert out["rag_telemetry"].retrieval_attempt == 2
    assert out["rag_telemetry"].query_rewrite is not None


def test_knowledge_node_hydration_rejects_traversal_and_protected_paths(tmp_path):
    """Explicit references to traversal paths or protected paths are strictly blocked."""
    from backend.graph.nodes import _hydrate_missing_referenced_files
    from backend.indexer.ast_chunker import chunk_file

    root = tmp_path / "repo"
    (root / "ledger").mkdir(parents=True)
    (root / "auth").mkdir(parents=True)
    (root / "secrets").mkdir(parents=True)

    outside_secret = tmp_path / "outside.py"
    outside_secret.write_text("API_KEY = 'secret'\n", encoding="utf-8")
    (root / ".env").write_text("SECRET=123\n", encoding="utf-8")
    (root / "auth" / "tokens.py").write_text("TOKEN = 'abc'\n", encoding="utf-8")
    (root / "secrets" / "keys.py").write_text("KEY = 'xyz'\n", encoding="utf-8")
    safe_file = root / "ledger" / "ok.py"
    safe_file.write_text("def ok():\n    return 1\n", encoding="utf-8")

    chunks, scores = _hydrate_missing_referenced_files(
        project_path=root,
        candidate_refs=[
            "../outside.py",
            "../../.env",
            ".env",
            ".env.local",
            "auth/tokens.py",
            "secrets/keys.py",
            "ledger/ok.py",
        ],
        repo_context=[],
        scores=[],
        all_chunks=[],
        chunk_file_fn=chunk_file,
    )

    hydrated_paths = [c.file_path for c in chunks]
    assert hydrated_paths == ["ledger/ok.py"]
    assert scores == [1.0]
