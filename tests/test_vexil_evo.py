import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from vexil_evo.core import (
    DeltaRecord,
    EpistemicOracleCommittee,
    FederatedDeltaMesh,
)
from vexil_evo.mcp_server import DeltaMeshMCPServer
from vexil_evo.openevolve_hook import evaluate as openevolve_evaluate
from vexil_evo.peptide_domain import PeptideFeaturizer, biophysical_ground_truth


class TestEpistemicEvoMesh(unittest.TestCase):
    def test_delta_mesh_dedup_and_contradiction(self):
        mesh = FederatedDeltaMesh()
        r1 = DeltaRecord("lab", "bio", (0.1, 0.2), 0.05, "NULL_RESULT", "lab://1")
        self.assertTrue(mesh.ingest(r1, prior_prediction=0.85))
        self.assertEqual(mesh.contradictions_logged, 1)
        self.assertFalse(mesh.ingest(r1, prior_prediction=0.10))
        self.assertEqual(len(mesh), 1)

    def test_rpn_ood_disagreement_exceeds_indistribution(self):
        mesh = FederatedDeltaMesh()
        rng = np.random.default_rng(0)
        for i in range(15):
            pt = (float(rng.uniform(-0.2, 0.2)), float(rng.uniform(-0.2, 0.2)))
            mesh.ingest(DeltaRecord("seed", "toy", pt, 0.5, "CONFIRMED", f"doi:{i}"))
        committee = EpistemicOracleCommittee(in_dim=2, num_oracles=5, seed=0)
        committee.recalibrate(mesh.pull_recalibration_batch(), steps=150)
        _, sig_id = committee.predict(np.array([[0.0, 0.0]], dtype=np.float32))
        _, sig_ood = committee.predict(np.array([[2.5, -2.5]], dtype=np.float32))
        self.assertGreater(float(sig_ood[0]), float(sig_id[0]))

    def test_peptide_featurizer_and_ground_truth(self):
        feats = PeptideFeaturizer.extract("KLLKLLKKLLKLLKKL")
        self.assertEqual(len(feats), PeptideFeaturizer.DIM)
        y = biophysical_ground_truth("KLLKLLKKLLKLLKKL")
        self.assertGreaterEqual(y, 0.0)
        self.assertLessEqual(y, 1.0)

    def test_mcp_server_jsonrpc(self):
        server = DeltaMeshMCPServer()
        init = server.handle_request({"jsonrpc": "2.0", "id": 1, "method": "initialize"})
        self.assertIn("serverInfo", init["result"])
        tools = server.handle_request({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
        self.assertEqual(len(tools["result"]["tools"]), 7)
        call = server.handle_request(
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {
                    "name": "ingest_delta",
                    "arguments": {
                        "source": "unit_test",
                        "domain": "peptide",
                        "features": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
                        "outcome_value": 0.02,
                        "outcome_status": "NULL_RESULT",
                        "provenance_uri": "doi:test/null",
                        "prior_prediction": 0.90,
                    },
                },
            }
        )
        body = json.loads(call["result"]["content"][0]["text"])
        self.assertEqual(body["contradictions_logged"], 1)

    def test_openevolve_hook(self):
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
            f.write('CANDIDATE_SEQUENCE = "KLLKLLKKLLKLLKKL"\n')
            tmp_path = f.name
        try:
            res = openevolve_evaluate(tmp_path)
            self.assertIn("combined_score", res)
            self.assertIn("sigma_ep", res)
            self.assertEqual(res["sequence"], "KLLKLLKKLLKLLKKL")
        finally:
            Path(tmp_path).unlink(missing_ok=True)


    def test_cosine_annealed_gamma(self):
        c = EpistemicOracleCommittee(in_dim=2, num_oracles=3, seed=0)
        self.assertAlmostEqual(c.set_annealed_gamma(0, 8, 1.0, 0.0), 1.0, places=5)
        self.assertAlmostEqual(c.set_annealed_gamma(7, 8, 1.0, 0.0), 0.0, places=5)
        mid = c.set_annealed_gamma(3, 8, 1.0, 0.0)
        self.assertTrue(0.0 < mid < 1.0)


    def test_semantic_embedding_similarity(self):
        from vexil_evo.embeddings import SpectralNGramEmbedder, cosine_similarity
        emb = SpectralNGramEmbedder(dim=32)
        v_amp1 = emb.embed("cationic amphipathic antimicrobial peptide helix")
        v_amp2 = emb.embed("amphipathic antimicrobial peptide membrane helix")
        v_other = emb.embed("quantum gravity black hole horizon entropy")
        self.assertGreater(cosine_similarity(v_amp1, v_amp2), cosine_similarity(v_amp1, v_other))

    def test_contradiction_triggered_axiom_inversion(self):
        from vexil_evo.axiom_inverter import AxiomInversionEngine
        from vexil_evo.core import ContradictionEvent
        failed = "ILLIVLLIVLLIVLLI"
        y_fail = biophysical_ground_truth(failed)
        ev = ContradictionEvent("abc", 0.91, y_fail, abs(0.91 - y_fail), "NULL_RESULT", "lab://1", 0.0)
        prop = AxiomInversionEngine(seed=7).invert(ev, failed_sequence=failed, n_proposals=4)
        self.assertEqual(len(prop.mutated_sequences), 4)
        best_mut = max(biophysical_ground_truth(s) for s in prop.mutated_sequences)
        self.assertGreater(best_mut, y_fail)


    def test_nan_and_invalid_inputs_rejected(self) -> None:
        mesh = FederatedDeltaMesh()
        with self.assertRaises(ValueError):
            mesh.ingest(DeltaRecord("t", "d", (float("nan"), 1.0), 0.5, "CONFIRMED", "u"))
        with self.assertRaises(ValueError):
            mesh.ingest(DeltaRecord("t", "d", (1.0, 2.0), float("inf"), "CONFIRMED", "u"))
        committee = EpistemicOracleCommittee(in_dim=4, num_oracles=3, seed=1)
        # 1D input should work smoothly
        mu, sig = committee.predict(np.array([0.1, 0.2, 0.3, 0.4], dtype=np.float32))
        self.assertEqual(mu.shape, (1,))
        self.assertEqual(sig.shape, (1,))
        # Wrong dimension rejected
        with self.assertRaises(ValueError):
            committee.predict(np.array([[0.1, 0.2]], dtype=np.float32))

    def test_mcp_dual_framing_and_vexil_evidence_receipt(self) -> None:
        import json, subprocess, sys
        server = DeltaMeshMCPServer()
        # Notification returns None
        self.assertIsNone(server.handle_request({"jsonrpc": "2.0", "method": "notifications/initialized"}))
        # Initialize negotiates 2025-06-18
        init = server.handle_request({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-06-18"}})
        self.assertEqual(init["result"]["protocolVersion"], "2025-06-18")
        self.assertEqual(init["result"]["serverInfo"]["name"], "vexil-evo")

        # Ingest + recalibrate + score + export Vexil evidence receipt
        r_ing = server.handle_request({
            "jsonrpc": "2.0", "id": 2, "method": "tools/call",
            "params": {
                "name": "ingest_delta",
                "arguments": {
                    "source": "wetlab", "domain": "peptide",
                    "features": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
                    "outcome_value": 0.05, "outcome_status": "NULL_RESULT",
                    "provenance_uri": "doi:10.0000/test", "prior_prediction": 0.85,
                },
            },
        })
        self.assertFalse(r_ing["result"]["isError"])
        r_rec = server.handle_request({
            "jsonrpc": "2.0", "id": 3, "method": "tools/call",
            "params": {"name": "recalibrate_oracles", "arguments": {"steps": 10}},
        })
        self.assertFalse(r_rec["result"]["isError"])
        r_sc = server.handle_request({
            "jsonrpc": "2.0", "id": 4, "method": "tools/call",
            "params": {"name": "score_candidates", "arguments": {"candidates": [[0.1, 0.2, 0.3, 0.4, 0.5, 0.6]]}},
        })
        self.assertFalse(r_sc["result"]["isError"])
        r_ev = server.handle_request({
            "jsonrpc": "2.0", "id": 5, "method": "tools/call",
            "params": {"name": "export_vexil_evidence", "arguments": {"domain": "peptide", "seed": 7}},
        })
        ev = json.loads(r_ev["result"]["content"][0]["text"])
        self.assertEqual(ev["schema"], "vexil.empirical_evidence.v1")
        self.assertEqual(ev["evidence_axes"]["formal"], "none")
        self.assertEqual(ev["opaque_axiom"], ["vexil-evo-surrogate"])
        self.assertEqual(len(ev["receipt_sha256"]), 64)

        # Subprocess Content-Length framing + malformed JSON -32700 check
        ping_req = json.dumps({"jsonrpc": "2.0", "id": 9, "method": "ping"}).encode("utf-8")
        bad_req = b"{bad"
        framed = (
            f"Content-Length: {len(ping_req)}\r\n\r\n".encode("ascii") + ping_req
            + f"Content-Length: {len(bad_req)}\r\n\r\n".encode("ascii") + bad_req
        )
        env = dict(__import__("os").environ); env["PYTHONPATH"] = "src"
        proc = subprocess.run([sys.executable, "-m", "vexil_evo.mcp_server"], input=framed, capture_output=True, timeout=10, env=env)
        self.assertEqual(proc.returncode, 0)
        self.assertIn(b'"id":9', proc.stdout)
        self.assertIn(b"-32700", proc.stdout)


if __name__ == "__main__":
    unittest.main()
