"""Production stdio JSON-RPC 2.0 MCP Server for vexil-evo (Vexil empirical companion).

Supports both Content-Length framed and newline-delimited JSON-RPC 2.0,
negotiates MCP protocolVersion (2025-06-18 / 2025-03-26 / 2024-11-05),
and exports Vexil-compatible tamper-evident SHA-256 Evidence receipts tagged
honestly with `opaque_axiom: ["vexil-evo-surrogate"]`.
"""

from __future__ import annotations

import hashlib
import json
import sys
from typing import Any, Dict, List, Optional

import numpy as np

from .connectors import ArxivDeltaConnector, BiorxivDeltaConnector, OpenAlexDeltaConnector
from .core import DeltaRecord, EpistemicOracleCommittee, FederatedDeltaMesh

SERVER_VERSION = "0.2.0"
SUPPORTED_PROTOCOLS = ("2025-06-18", "2025-03-26", "2024-11-05")


class DeltaMeshMCPServer:
    """Exposes vexil-evo empirical search, delta mesh, and Vexil receipt tools over MCP."""

    TOOLS = [
        {
            "name": "ingest_delta",
            "description": "Ingest a confirmed, null, or refuted scientific observation into the Delta Mesh.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "source": {"type": "string"},
                    "domain": {"type": "string"},
                    "features": {"type": "array", "items": {"type": "number"}},
                    "outcome_value": {"type": "number"},
                    "outcome_status": {"type": "string", "enum": ["CONFIRMED", "NULL_RESULT", "REFUTED"]},
                    "provenance_uri": {"type": "string"},
                    "prior_prediction": {"type": "number"},
                },
                "required": ["source", "domain", "features", "outcome_value", "outcome_status", "provenance_uri"],
            },
        },
        {
            "name": "score_candidates",
            "description": "Score candidate feature vectors with the K-Oracle RPN committee (mu, sigma_ep, j_safe, j_lab).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "candidates": {
                        "type": "array",
                        "items": {"type": "array", "items": {"type": "number"}},
                    },
                    "beta_safe": {"type": "number"},
                    "gamma_explore": {"type": "number"},
                },
                "required": ["candidates"],
            },
        },
        {
            "name": "recalibrate_oracles",
            "description": "Recalibrate the K-Oracle RPN committee on ingested DeltaRecords (weighting NULL/REFUTED 1.75x).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "steps": {"type": "integer"},
                    "max_items": {"type": "integer"},
                    "null_weight": {"type": "number"},
                },
            },
        },
        {
            "name": "poll_live_feeds",
            "description": "Poll live arXiv, bioRxiv, or OpenAlex APIs and ingest scientific deltas.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "provider": {"type": "string", "enum": ["arxiv", "biorxiv", "openalex"]},
                    "query": {"type": "string"},
                    "max_results": {"type": "integer"},
                },
                "required": ["provider"],
            },
        },
        {
            "name": "query_contradictions",
            "description": "Return empirical records that contradicted surrogate predictions.",
            "inputSchema": {"type": "object", "properties": {}},
        },
        {
            "name": "pull_recalibration_batch",
            "description": "Fetch prioritized DeltaRecords for oracle recalibration.",
            "inputSchema": {
                "type": "object",
                "properties": {"max_items": {"type": "integer"}},
            },
        },
        {
            "name": "export_vexil_evidence",
            "description": "Export a tamper-evident Vexil-compatible SHA-256 Evidence receipt (honestly tagged as opaque_axiom).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "domain": {"type": "string"},
                    "seed": {"type": "integer"},
                },
            },
        },
    ]

    def __init__(
        self,
        mesh: Optional[FederatedDeltaMesh] = None,
        committee: Optional[EpistemicOracleCommittee] = None,
    ) -> None:
        self.mesh = mesh or FederatedDeltaMesh()
        self.committee = committee

    def _ensure_committee(self, dim: int) -> EpistemicOracleCommittee:
        if self.committee is None or self.committee.in_dim != dim:
            self.committee = EpistemicOracleCommittee(in_dim=dim, num_oracles=5, seed=42)
        return self.committee

    def handle_request(self, req: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        if not isinstance(req, dict):
            return {"jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": "Invalid Request"}}

        req_id = req.get("id")
        method = req.get("method", "")
        params = req.get("params") or {}

        # Notifications have no id and must not receive a response
        if method.startswith("notifications/") or (req_id is None and method == "initialized"):
            return None

        if method == "ping":
            return {"jsonrpc": "2.0", "id": req_id, "result": {}}

        if method == "initialize":
            client_proto = params.get("protocolVersion", SUPPORTED_PROTOCOLS[0])
            proto = client_proto if client_proto in SUPPORTED_PROTOCOLS else SUPPORTED_PROTOCOLS[0]
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": proto,
                    "serverInfo": {"name": "vexil-evo", "version": SERVER_VERSION},
                    "capabilities": {"tools": {}},
                },
            }

        if method == "tools/list":
            return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": self.TOOLS}}

        if method == "tools/call":
            name = params.get("name")
            args = params.get("arguments") or {}
            if not isinstance(args, dict):
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "isError": True,
                        "content": [{"type": "text", "text": json.dumps({"error": "arguments must be an object"})}],
                    },
                }
            try:
                payload = self._dispatch_tool(str(name), args)
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "isError": False,
                        "content": [{"type": "text", "text": json.dumps(payload)}],
                    },
                }
            except Exception as exc:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "isError": True,
                        "content": [{"type": "text", "text": json.dumps({"error": str(exc)})}],
                    },
                }

        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32601, "message": f"Method not found: {method}"},
        }

    def _dispatch_tool(self, name: str, args: Dict[str, Any]) -> Dict[str, Any]:
        if name == "ingest_delta":
            rec = DeltaRecord(
                source=str(args["source"]),
                domain=str(args["domain"]),
                features=tuple(float(v) for v in args["features"]),
                outcome_value=float(args["outcome_value"]),
                outcome_status=args["outcome_status"],
                provenance_uri=str(args["provenance_uri"]),
            )
            prior_pred = float(args["prior_prediction"]) if args.get("prior_prediction") is not None else None
            is_new = self.mesh.ingest(rec, prior_prediction=prior_pred)
            return {
                "ingested": is_new,
                "hypothesis_hash": rec.hypothesis_hash,
                "mesh_size": len(self.mesh),
                "contradictions_logged": self.mesh.contradictions_logged,
            }

        if name == "score_candidates":
            cands = args.get("candidates") or []
            if not cands or not isinstance(cands[0], list) or not cands[0]:
                raise ValueError("candidates must be a non-empty list of non-empty numeric feature vectors.")
            dim = len(cands[0])
            committee = self._ensure_committee(dim)
            if "beta_safe" in args:
                committee.beta_safe = float(args["beta_safe"])
            if "gamma_explore" in args:
                committee.gamma_explore = float(args["gamma_explore"])
            arr = np.array([[float(v) for v in row] for row in cands], dtype=np.float32)
            scores = committee.score_candidates(arr)
            items = []
            for i in range(len(cands)):
                items.append({
                    "index": i,
                    "mu": round(float(scores["mu"][i]), 6),
                    "sigma_ep": round(float(scores["sigma_ep"][i]), 6),
                    "j_safe": round(float(scores["j_safe"][i]), 6),
                    "j_lab": round(float(scores["j_lab"][i]), 6),
                })
            return {"count": len(items), "backend": committee.backend, "scores": items}

        if name == "recalibrate_oracles":
            max_items = max(1, min(512, int(args.get("max_items", 128))))
            steps = max(1, min(500, int(args.get("steps", 80))))
            null_weight = max(0.1, min(10.0, float(args.get("null_weight", 1.75))))
            batch = self.mesh.pull_recalibration_batch(max_items=max_items)
            if not batch:
                return {"recalibrated": False, "reason": "DeltaMesh is empty", "loss": 0.0}
            dim = len(batch[0].features)
            compat = [r for r in batch if len(r.features) == dim]
            committee = self._ensure_committee(dim)
            loss = committee.recalibrate(compat, steps=steps, null_weight=null_weight)
            return {
                "recalibrated": True,
                "records_used": len(compat),
                "dim": dim,
                "backend": committee.backend,
                "loss": round(float(loss), 6),
            }

        if name == "poll_live_feeds":
            provider = str(args["provider"])
            max_results = max(1, min(50, int(args.get("max_results", 5))))
            query = str(args.get("query", "cat:q-bio.BM" if provider == "arxiv" else "protein design"))
            if provider == "arxiv":
                recs = ArxivDeltaConnector().fetch(query=query, max_results=max_results)
            elif provider == "biorxiv":
                recs = BiorxivDeltaConnector().fetch(max_results=max_results)
            elif provider == "openalex":
                recs = OpenAlexDeltaConnector().fetch(search=query, max_results=max_results)
            else:
                raise ValueError(f"Unknown provider: {provider}")
            added = sum(1 for r in recs if self.mesh.ingest(r))
            return {"provider": provider, "fetched": len(recs), "added": added, "mesh_size": len(self.mesh)}

        if name == "query_contradictions":
            items: List[Dict[str, Any]] = [
                {
                    "hypothesis_hash": c.hypothesis_hash,
                    "prior_prediction": c.prior_prediction,
                    "outcome_value": c.outcome_value,
                    "delta_error": c.delta_error,
                    "outcome_status": c.outcome_status,
                    "provenance_uri": c.provenance_uri,
                }
                for c in self.mesh.contradictions
            ]
            return {"count": len(items), "contradictions": items}

        if name == "pull_recalibration_batch":
            max_items = max(1, min(512, int(args.get("max_items", 64))))
            batch = self.mesh.pull_recalibration_batch(max_items=max_items)
            return {
                "count": len(batch),
                "records": [
                    {
                        "source": r.source,
                        "domain": r.domain,
                        "features": list(r.features),
                        "outcome_value": r.outcome_value,
                        "outcome_status": r.outcome_status,
                        "provenance_uri": r.provenance_uri,
                    }
                    for r in batch
                ],
            }

        if name == "export_vexil_evidence":
            domain = str(args.get("domain", "empirical_discovery"))
            seed = int(args.get("seed", 42))
            records = self.mesh.all_records()
            body = {
                "schema": "vexil.empirical_evidence.v1",
                "companion": f"vexil-evo/{SERVER_VERSION}",
                "domain": domain,
                "seed": seed,
                "evidence_axes": {
                    "formal": "none",
                    "numeric": "tol_banded",
                    "empirical": "sampled" if records else "none",
                    "repro": "seeded",
                },
                "opaque_axiom": ["vexil-evo-surrogate"],
                "mesh_size": len(records),
                "contradictions_logged": self.mesh.contradictions_logged,
                "hypothesis_hashes": sorted(r.hypothesis_hash for r in records),
            }
            canonical = json.dumps(body, sort_keys=True, separators=(",", ":"))
            body["receipt_sha256"] = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
            return body

        raise ValueError(f"Unknown tool: {name}")


def _write_framed(payload: Dict[str, Any], use_content_length: bool) -> None:
    raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    if use_content_length:
        header = f"Content-Length: {len(raw)}\r\n\r\n".encode("ascii")
        sys.stdout.buffer.write(header + raw)
    else:
        sys.stdout.buffer.write(raw + b"\n")
    sys.stdout.buffer.flush()


def main() -> None:
    server = DeltaMeshMCPServer()
    stdin_buf = sys.stdin.buffer
    while True:
        line = stdin_buf.readline()
        if not line:
            break
        stripped = line.strip()
        if not stripped:
            continue

        use_cl = False
        if stripped.lower().startswith(b"content-length:"):
            use_cl = True
            try:
                content_len = int(stripped.split(b":", 1)[1].strip())
            except ValueError:
                _write_framed({"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Invalid Content-Length"}}, True)
                continue
            # Consume remaining headers until blank line
            while True:
                hdr = stdin_buf.readline()
                if not hdr or hdr in (b"\r\n", b"\n"):
                    break
            body_bytes = stdin_buf.read(content_len)
        else:
            body_bytes = stripped

        try:
            req = json.loads(body_bytes.decode("utf-8"))
        except Exception as exc:
            _write_framed({"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": f"Parse error: {exc}"}}, use_cl)
            continue

        resp = server.handle_request(req)
        if resp is not None:
            _write_framed(resp, use_cl)


if __name__ == "__main__":
    main()
