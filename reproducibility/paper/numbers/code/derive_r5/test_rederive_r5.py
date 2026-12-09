"""test_rederive_r5.py -- EXEC-PIPE 2026-12-09, registry batch R5. Tests of the N = 14 re-derive (rederive_meg14.py):
the shadow takes the N = 14 Fig S6 caption facts (the supp derive checks them against group_fusion.json), and the
recorded R5 run has no failed supp check. Usage: python3 -I -B test_rederive_r5.py"""
import json
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import rederive_meg14 as RD  # noqa: E402


class TestRederiveR5(unittest.TestCase):
    def test_figS6_facts_replaced(self):
        self.assertIn("figures/out/FigS6.caption_facts.json", RD.REPLACE)
        src = RD.REPLACE["figures/out/FigS6.caption_facts.json"]
        self.assertTrue(Path(src).is_absolute() and Path(src).name == "FigS6.caption_facts.json")

    def test_recorded_run_supp_checks_pass(self):
        man = json.loads((RD.OUT / "REDERIVE_MANIFEST.json").read_text())
        self.assertTrue(man["ok"])
        self.assertIn("figures/out/FigS6.caption_facts.json", man["replaced"])
        self.assertEqual(man["scripts"]["supp"]["failed_checks"], [])

    def test_every_c_time_group_registered(self):
        """coordinator 2026-12-09: every HuBERT crossnobis time group of the N = 14 Q3 derive (c_grpN_nlayers / _start /
        _end, N = 1.. as many as the derive finds) is a pinned R5 key with the derived value."""
        import re
        li = HERE.parents[1]
        pin = json.loads((li / "registry_pin_v4.json").read_text())
        reg = json.loads((li.parents[1] / pin["registry"]).read_text())["entries"]
        q3 = json.loads((li / "derived_r5" / "q3_derived.json").read_text())["values"]
        ks = sorted(k for k in q3 if re.fullmatch(r"c_grp\d+_(nlayers|start|end)", k))
        self.assertTrue(any(k.startswith("c_grp4_") for k in ks))
        for k in ks:
            with self.subTest(key=k):
                e = reg.get("real.q3." + k)
                self.assertIsNotNone(e)
                self.assertEqual(e["value"], q3[k]["value"])
                self.assertEqual(e["layer"], "real_r5")
                self.assertTrue(e["verified"] and e["verified_by"])

    def test_coordinator_batch2(self):
        """coordinator 2026-12-09 (one R5 re-pin with c_grp4): Table P row 23, the Fig S6 fusion clusters at N = 8,
        the DV-C19 design facts as pinned R5 keys equal to their files; the Table S2 first-group time keeps its
        protocol-timeline key (no R5 key, listed as unchanged in R5_KEY_MAP)."""
        li = HERE.parents[1]
        root = li.parents[1]
        pin = json.loads((li / "registry_pin_v4.json").read_text())
        reg = json.loads((root / pin["registry"]).read_text())["entries"]
        q3 = json.loads((li / "derived_r5" / "q3_derived.json").read_text())["values"]
        gf = json.loads((root / "v4/results_remote/v4/real_meg14/results/group/group_fusion.json").read_text())
        old = json.loads((root / "v3/repo_release/v3/real/code/config_real.json").read_text())
        new = json.loads((root / "v4/results_remote/v4/real_meg14/config_real_meg14.json").read_text())
        wrap = json.loads((root / "v4/results_remote/v4/real_meg14/status/WRAP_m14_epochs_E6.json").read_text())
        want = {"real.q3.tabP_r23_" + f: q3["tabP_r23_" + f]["value"] for f in ("start", "end", "p")}
        for c in ("partial", "plain"):
            for f in ("n_nodes", "p_fwer"):
                want[f"real.group_fusion.{c}.clusters.0.{f}"] = gf[c]["clusters"][0][f]
        want["real.dvc19.extraction_date"] = wrap["start_utc"][:10]
        want["real.dvc19.exhaustive_cap_old"] = old["cluster"]["exhaustive_max_n"]
        want["real.dvc19.exhaustive_cap_new"] = new["cluster"]["exhaustive_max_n"]
        for k, v in want.items():
            with self.subTest(key=k):
                self.assertIn(k, reg)
                self.assertEqual(reg[k]["value"], v)
                self.assertTrue(reg[k]["verified"] and reg[k]["verified_by"])
        for k in ("real.dvc19.extraction_date", "real.dvc19.exhaustive_cap_old", "real.dvc19.exhaustive_cap_new"):
            self.assertEqual(reg[k]["kind"], "design")
            self.assertIn("DV_FACTS_E6E7.md", reg[k]["verified_by"])
        km = json.loads((li / "R5_KEY_MAP.json").read_text())
        for f in ("hh", "mm"):
            self.assertNotIn(f"real.methods.first_group_{f}", reg)
            old_key = f"num:manuscript/derived/methods_derived.json:values/first_group_{f}/value"
            self.assertFalse([r for r in km["replaced"] if r["old_key"] == old_key])
            u = [r for r in km["unchanged"] if r["old_key"] == old_key]
            self.assertEqual(len(u), 1)
            self.assertTrue(u[0]["reason"].startswith("unchanged (protocol timeline)"))

    def test_fusion_cluster_p_two_sided_and_renders(self):
        """coordinator 2026-12-09: the Fig S6 fusion cluster p values carry p_test.sided = two (stats_real
        .cluster_test_graph, two-sided) with the source recorded, so they render."""
        li = HERE.parents[1]
        root = li.parents[1]
        pin = json.loads((li / "registry_pin_v4.json").read_text())
        reg = json.loads((root / pin["registry"]).read_text())["entries"]
        sys.path.insert(0, str(root / "v4" / "manuscript" / "tools"))
        import resolve_v4 as RV
        for c in ("partial", "plain"):
            k = f"real.group_fusion.{c}.clusters.0.p_fwer"
            with self.subTest(key=k):
                pt = reg[k]["p_test"]
                self.assertEqual((pt["sided"], pt["n_signs"]), ("two", 256))
                self.assertIn("cluster_test_graph", pt["sided_source"])
                self.assertTrue(RV.resolve(k, ".4f"))
        self.assertEqual(reg["real.dvc19.extraction_date"]["fmt_hint"], "date")


if __name__ == "__main__":
    unittest.main()
