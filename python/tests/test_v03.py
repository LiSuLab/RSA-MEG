#!/usr/bin/env python3
"""Unit tests of the rsa_meeg 0.3 interface, defaults and byte-identical v3 modules (TEST data only).

Run from the repository root:  python -m unittest discover -s python/tests -t python/tests -v
Optional: RSA_MEEG_V3_ORIGINALS=<v3 run folder holding sim/code and real/code> also compares the v3 modules with the
originals that produced the v3 results.
"""
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
import warnings
from pathlib import Path

import numpy as np
from scipy.spatial.distance import pdist
from scipy.stats import spearmanr, rankdata

HERE = Path(__file__).resolve().parent
PYDIR = HERE.parent
REPO = PYDIR.parent
sys.path.insert(0, str(PYDIR))
sys.path.insert(0, str(HERE))

import rsa_meeg  # noqa: E402
from rsa_meeg import defaults, source, sensor, inference, experimental, integrity  # noqa: E402
from rsa_meeg.v3core.simlib import methods as v3m  # noqa: E402
from rsa_meeg.v3core.real import rsa_core as v3rc  # noqa: E402
import v03_fixture as fx  # noqa: E402

FIXTURE = HERE / "fixtures" / "v03_cross_language.json"


class TestIntegrity(unittest.TestCase):
    def test_v3core_identical_to_manifest_and_repository_copies(self):
        r = integrity.verify_v3core(repo_root=str(REPO))
        self.assertTrue(r["all_identical"], r)
        self.assertEqual(r["n_files"], 5)

    def test_v3core_identical_to_originals(self):
        root = os.environ.get("RSA_MEEG_V3_ORIGINALS")
        if not root:
            self.skipTest("RSA_MEEG_V3_ORIGINALS not set")
        r = integrity.verify_v3core(repo_root=str(REPO), original_roots=[root])
        self.assertTrue(r["all_identical"], r)
        self.assertTrue(all(all(v is True for v in f["originals"].values()) for f in r["files"]))

    def test_tampered_copy_is_detected(self):
        with tempfile.TemporaryDirectory() as td:
            pkg = Path(td) / "rsa_meeg"
            shutil.copytree(PYDIR / "rsa_meeg", pkg, ignore=shutil.ignore_patterns("__pycache__"))
            f = pkg / "v3core" / "real" / "rsa_core.py"
            b = bytearray(f.read_bytes())
            b[-2] = ord(" ") if b[-2] != ord(" ") else ord("#")
            f.write_bytes(bytes(b))
            r = integrity.verify_v3core(package_dir=str(pkg))
            self.assertFalse(r["all_identical"])
            bad = [x["package_path"] for x in r["files"] if not x["package_matches_manifest"]]
            self.assertEqual(bad, ["python/rsa_meeg/v3core/real/rsa_core.py"])

    def test_missing_original_counts_as_not_identical(self):
        with tempfile.TemporaryDirectory() as td:
            r = integrity.verify_v3core(original_roots=[td])
            self.assertFalse(r["all_identical"])


class TestDefaults(unittest.TestCase):
    def test_version(self):
        self.assertEqual(rsa_meeg.__version__, "0.3.0")
        self.assertEqual(defaults.VERSION, "0.3.0")

    def test_recommended_settings(self):
        self.assertEqual(defaults.source_default("meg"), "M1")
        self.assertEqual(defaults.SOURCE_COMPANION_MAP, {"meg": "U3", "eeg": "U3"})
        self.assertEqual(defaults.SOURCE_CROSSNOBIS_NORMALISATION, "diagonal")
        self.assertEqual(defaults.SENSOR_ROI_DISTANCE, "crossnobis")
        self.assertEqual(defaults.SENSOR_ROI_NORMALISATION, "full")
        self.assertEqual(defaults.SENSOR_ROI_ALSO_REPORT, ("correlation",))
        self.assertEqual(defaults.METHOD_NAMES["M1"], "correlation RSA")
        self.assertEqual(defaults.METHOD_NAMES["M2d"], "crossnobis with diagonal normalisation")
        self.assertEqual(defaults.METHOD_NAMES["U3"], "neighbourhood ANOVA map")
        self.assertEqual(defaults.METHOD_NAMES["U1"], "cross-validated ANOVA map")
        self.assertEqual(defaults.METHOD_NAMES["U2"], "encoding model")

    def test_shipped_eeg_default_is_m2d(self):
        self.assertEqual(
            defaults.EEG_EXPERIMENT_A_OUTCOME, "M2d",
            "pins the released Experiment A decision (EEG source-space default M2d); decision files "
            "predictions.json md5 4472132448c1de0f280638a08daf48ff and addendum1_eval.json md5 "
            "0b6fe1dc0b05d5cb3540145185b5f2c7")
        self.assertEqual(defaults.resolve_source_method("eeg", None), "M2d")

    def test_eeg_outcomes(self):
        self.assertIn(defaults.EEG_EXPERIMENT_A_OUTCOME, defaults.EEG_OUTCOMES)
        for o, want in (("M1", "M1"), ("M2d", "M2d"), ("pending", None), ("undetermined", None), ("tie", None)):
            self.assertEqual(defaults.eeg_source_default(o), want)
            if want is None:
                with self.assertRaises(defaults.EEGMethodRequired):
                    defaults.resolve_source_method("eeg", None, outcome=o)
            else:
                self.assertEqual(defaults.resolve_source_method("eeg", None, outcome=o), want)
            for m in ("M1", "M2d", "M2e"):                # an explicit method always works
                self.assertEqual(defaults.resolve_source_method("eeg", m, outcome=o), m)
            self.assertEqual(defaults.resolve_source_method("meg", None, outcome=o), "M1")
        with self.assertRaises(ValueError):
            defaults.eeg_source_default("M2")

    def test_full_normalisation_and_unknown_methods_refused_in_source_space(self):
        for mod in ("meg", "eeg"):
            for bad in ("M2", "full", "U1", "crossnobis"):
                with self.assertRaises(ValueError):
                    defaults.resolve_source_method(mod, bad)
        with self.assertRaises(ValueError):
            defaults.resolve_source_method("fmri", "M1")

    def test_eeg_method_required_is_a_value_error(self):
        self.assertTrue(issubclass(defaults.EEGMethodRequired, ValueError))

    def test_table_follows_constants(self):
        rows = defaults.as_table("pending")
        self.assertEqual([r["setting"] for r in rows],
                         ["Source-space searchlight RSA", "Model-free companion map",
                          "Crossnobis normalisation in source-space searchlights", "Sensor and ROI tests",
                          "MEG+EEG joint readout and fusion"])
        self.assertEqual(rows[0]["MEG"], "correlation RSA (M1)")
        self.assertTrue(rows[0]["EEG"].startswith("explicit choice"))
        self.assertEqual(defaults.as_table("M2d")[0]["EEG"], "crossnobis with diagonal normalisation (M2d)")
        self.assertEqual(defaults.as_table("M1")[0]["EEG"], "correlation RSA (M1)")
        self.assertIn("EEG default status: tie", defaults.as_table("tie")[0]["EEG"])
        self.assertEqual(rows[4]["MEG"], "experimental")
        for r in rows:
            self.assertEqual(set(r), set(defaults.COLUMNS))

    def test_generated_docs_match_code(self):
        self.assertEqual((REPO / "docs" / "defaults_table.json").read_text(), defaults.as_json())
        md = (REPO / "docs" / "DEFAULTS.md").read_text()
        block = md.split(defaults.DOCS_BEGIN + "\n", 1)[1].split(defaults.DOCS_END, 1)[0]
        self.assertEqual(block, defaults.as_markdown())

    def test_write_docs_regenerates_both_files(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            (d / "DEFAULTS.md").write_text("intro\n" + defaults.DOCS_BEGIN + "\nstale table\n" + defaults.DOCS_END
                                           + "\nrest\n")
            defaults.write_docs(d)
            self.assertEqual((d / "DEFAULTS.md").read_text(), "intro\n" + defaults.DOCS_BEGIN + "\n"
                             + defaults.as_markdown() + defaults.DOCS_END + "\nrest\n")
            self.assertEqual((d / "defaults_table.json").read_text(), defaults.as_json())
            (d / "DEFAULTS.md").write_text("no markers\n")
            with self.assertRaises(ValueError):
                defaults.write_docs(d)

    def test_matlab_defaults_in_sync(self):
        m = (REPO / "+rsa_meeg" / "defaults.m").read_text()
        got = re.findall(r"^d\.eeg_experiment_a_outcome = '([^']*)';", m, flags=re.M)
        self.assertEqual(got, [defaults.EEG_EXPERIMENT_A_OUTCOME])
        self.assertIn(f"d.meg_source_searchlight_method = '{defaults.MEG_SOURCE_SEARCHLIGHT_METHOD}';", m)
        self.assertIn(f"d.source_crossnobis_normalisation = '{defaults.SOURCE_CROSSNOBIS_NORMALISATION}';", m)
        self.assertIn(f"d.sensor_roi_normalisation = '{defaults.SENSOR_ROI_NORMALISATION}';", m)
        v = (REPO / "+rsa_meeg" / "version.m").read_text()
        self.assertIn(f"v = '{rsa_meeg.__version__}';", v)

    def test_python_constant_is_one_line(self):
        src = (PYDIR / "rsa_meeg" / "defaults.py").read_text()
        self.assertEqual(len(re.findall(r'^EEG_EXPERIMENT_A_OUTCOME = "[A-Za-z0-9]+"$', src, flags=re.M)), 1)

    def test_one_line_switch_sets_the_eeg_default(self):
        """Apply the one-line change (each outcome) to a copy of the package and run it in a fresh interpreter."""
        src = (PYDIR / "rsa_meeg" / "defaults.py").read_text()
        for outcome, want in (("M1", "M1"), ("M2d", "M2d"), ("tie", "raises"), ("undetermined", "raises")):
            with tempfile.TemporaryDirectory() as td:
                pkg = Path(td) / "rsa_meeg"
                shutil.copytree(PYDIR / "rsa_meeg", pkg, ignore=shutil.ignore_patterns("__pycache__"))
                new = re.sub(r'^EEG_EXPERIMENT_A_OUTCOME = "[A-Za-z0-9]+"$',
                             f'EEG_EXPERIMENT_A_OUTCOME = "{outcome}"', src, count=1, flags=re.M)
                self.assertEqual(sum(a != b for a, b in zip(src.splitlines(), new.splitlines())),
                                 0 if defaults.EEG_EXPERIMENT_A_OUTCOME == outcome else 1)
                (pkg / "defaults.py").write_text(new)
                code = ("import sys; sys.path.insert(0, sys.argv[1]); sys.path.insert(0, sys.argv[2]);"
                        "import rsa_meeg, v03_fixture as fx;"
                        "Y, m, sl, _ = fx.source_data();"
                        "\ntry:\n r = rsa_meeg.source.searchlight_rsa(Y, sl, m, modality='eeg'); print(r['method'])"
                        "\nexcept rsa_meeg.defaults.EEGMethodRequired: print('raises')")
                out = subprocess.run([sys.executable, "-I", "-B", "-c", code, td, str(HERE)], capture_output=True,
                                     text=True, env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
                self.assertEqual(out.returncode, 0, out.stderr)
                self.assertEqual(out.stdout.strip(), want)


def _spearman_loop(D, model):
    return spearmanr(D, model).correlation


class TestSource(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.Y, cls.m, cls.sl, cls.nbrs = fx.source_data()

    def test_meg_default_is_m1_with_u3_companion(self):
        r = source.searchlight_rsa(self.Y, self.sl, self.m, modality="meg")
        self.assertEqual(r["method"], "M1")
        self.assertEqual(r["method_name"], "correlation RSA")
        self.assertEqual(r["companion_name"], "neighbourhood ANOVA map (U3)")
        self.assertEqual(r["map"].shape, (self.Y.shape[0],))

    def test_eeg_without_method_follows_the_constant(self):
        want = defaults.eeg_source_default()
        if want is None:
            with self.assertRaises(defaults.EEGMethodRequired):
                source.searchlight_rsa(self.Y, self.sl, self.m, modality="eeg")
        else:
            self.assertEqual(source.searchlight_rsa(self.Y, self.sl, self.m, modality="eeg")["method"], want)
        for meth in ("M1", "M2d", "M2e"):
            self.assertEqual(source.searchlight_rsa(self.Y, self.sl, self.m, modality="eeg", method=meth)["method"],
                             meth)

    def test_full_normalisation_refused(self):
        for mod in ("meg", "eeg"):
            with self.assertRaises(ValueError):
                source.searchlight_rsa(self.Y, self.sl, self.m, modality=mod, method="M2")

    def test_explicit_m2e_runs_the_v3_searchlight(self):
        E = v3m.univariate(self.Y)[3]
        diag = v3m.searchlight_rsa_diag(v3m.cv_pair_distances(self.Y), np.einsum("vn,vn->v", E, E) / E.shape[1],
                                        self.sl, [source.model_rank_vector(self.m)])
        for mod in ("meg", "eeg"):
            r = source.searchlight_rsa(self.Y, self.sl, self.m, modality=mod, method="M2e")
            self.assertEqual((r["method"], r["method_name"]), ("M2e", "crossnobis without normalisation"))
            self.assertEqual(r["map"].shape, (self.Y.shape[0],))
            self.assertTrue(np.all(np.isfinite(r["map"])))
            np.testing.assert_array_equal(r["map"], diag["M2e"][0])
            self.assertEqual(r["companion_name"], "neighbourhood ANOVA map (U3)")

    def test_wrappers_equal_direct_v3_calls(self):
        Y = self.Y
        mr = source.model_rank_vector(self.m)
        U1, F, Ym, E = v3m.univariate(Y)
        Fz = np.linalg.cholesky(np.cov(E) + 1e-6 * np.eye(Y.shape[0])).astype(np.float32)   # any factor: M1 ignores it
        full = v3m.searchlight_rsa(Y, Ym, E, Fz, self.sl, [mr], do_m1=True, do_m2=True)
        diag = v3m.searchlight_rsa_diag(v3m.cv_pair_distances(Y), np.einsum("vn,vn->v", E, E) / E.shape[1],
                                        self.sl, [mr])
        a = source.searchlight_rsa(Y, self.sl, self.m, modality="meg")
        b = source.searchlight_rsa(Y, self.sl, self.m, modality="eeg", method="M2d")
        np.testing.assert_array_equal(a["map"], full["M1"][0])
        np.testing.assert_array_equal(b["map"], diag["M2d"][0])
        np.testing.assert_array_equal(a["U1"], U1)
        np.testing.assert_array_equal(a["companion"], self.sl.A_mean @ U1)
        np.testing.assert_array_equal(source.residual_variance(Y), np.einsum("vn,vn->v", E, E) / E.shape[1])
        np.testing.assert_array_equal(source.anova_maps(Y)["F"], F)

    def test_m1_m2d_u3_against_explicit_loops(self):
        Y = self.Y.astype(np.float64)
        V, R, C = Y.shape
        a = source.searchlight_rsa(Y, self.sl, self.m, modality="meg")
        b = source.searchlight_rsa(Y, self.sl, self.m, modality="eeg", method="M2d")
        Ym = Y.mean(1)
        E = Y - Ym[:, None, :]
        var = (E ** 2).sum((1, 2)) / (R * C)
        sw2 = (E ** 2).sum((1, 2)) / (C * (R - 1))
        U1 = np.zeros(V)
        for v in range(V):                                  # U1 = mean over pairs of distinct reps of the cross term
            acc = 0.0
            for r1 in range(R):
                for r2 in range(R):
                    if r1 != r2:
                        x1, x2 = Y[v, r1] - Y[v, r1].mean(), Y[v, r2] - Y[v, r2].mean()
                        acc += x1 @ x2
            U1[v] = acc / (R * (R - 1)) / (C - 1) / sw2[v]
        np.testing.assert_allclose(a["U1"], U1, rtol=1e-10, atol=1e-12)
        iu = np.triu_indices(C, 1)
        for v in range(V):
            nb = self.nbrs[v]
            self.assertIn(v, nb)
            # M1: correlation distance of condition means centred across the searchlight sources
            P = Ym[nb] - Ym[nb].mean(0, keepdims=True)
            D1 = pdist(P.T, metric="correlation")
            self.assertAlmostEqual(a["map"][v], _spearman_loop(D1, self.m), places=5)
            # M2d: crossnobis over pairs of distinct repetitions with Sigma = diag(residual variance)
            D2 = np.zeros(iu[0].size)
            for r1 in range(R):
                for r2 in range(R):
                    if r1 != r2:
                        d1 = (Y[nb, r1][:, iu[0]] - Y[nb, r1][:, iu[1]]) / np.sqrt(var[nb])[:, None]
                        d2 = (Y[nb, r2][:, iu[0]] - Y[nb, r2][:, iu[1]]) / np.sqrt(var[nb])[:, None]
                        D2 += (d1 * d2).sum(0)
            self.assertAlmostEqual(b["map"][v], _spearman_loop(D2, self.m), places=5)
            self.assertAlmostEqual(a["companion"][v], a["U1"][nb].mean(), places=10)

    def test_test_data_have_no_ties(self):
        self.assertEqual(np.unique(self.m).size, self.m.size)
        a = source.searchlight_rsa(self.Y, self.sl, self.m, modality="meg", rdm_centres=range(self.Y.shape[0]))
        b = source.searchlight_rsa(self.Y, self.sl, self.m, modality="eeg", method="M2d",
                                   rdm_centres=range(self.Y.shape[0]))
        for r in (a, b):
            for v, d in r["rdms"].items():
                self.assertEqual(np.unique(d).size, d.size, (r["method"], v))

    def test_model_rank_vector(self):
        r = source.model_rank_vector([3.0, 1.0, 1.0, 2.0])
        want = rankdata([3.0, 1.0, 1.0, 2.0])
        want = (want - want.mean()) / np.linalg.norm(want - want.mean())
        np.testing.assert_allclose(r, want)

    def test_input_checks(self):
        with self.assertRaises(ValueError):
            source.searchlight_rsa(self.Y[:, :1], self.sl, self.m, modality="meg")
        with self.assertRaises(ValueError):
            source.searchlight_rsa(self.Y, self.sl, self.m[:-1], modality="meg")
        with self.assertRaises(ValueError):
            source.searchlight_rsa(self.Y[:-1], self.sl, self.m, modality="meg")
        Yn = self.Y.copy()
        Yn[0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            source.searchlight_rsa(Yn, self.sl, self.m, modality="meg")


class TestSensor(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.X, cls.mask, cls.wins = fx.sensor_data()

    def test_default_returns_crossnobis_full_and_correlation(self):
        r = sensor.sensor_rdms(self.X, self.mask, self.wins)
        self.assertEqual(r["normalisation"], "full")
        self.assertEqual(r["crossnobis"].shape, (2, 2016))
        self.assertEqual(r["correlation"].shape, (2, 2016))

    def test_wrapper_equals_direct_v3_calls(self):
        r = sensor.sensor_rdms(self.X, self.mask, self.wins)
        Wm, sh = v3rc.whitener(self.X, self.mask)
        cn, nmin = v3rc.crossnobis_windows(v3rc.apply_whitener(self.X, Wm), self.mask, self.wins)
        np.testing.assert_array_equal(r["crossnobis"], cn)
        np.testing.assert_array_equal(r["correlation"], v3rc.correlation_windows(self.X, self.mask, self.wins))
        self.assertEqual(r["lw_shrinkage"], sh)
        self.assertEqual(r["crossnobis_min_fold_pairs"], nmin)

    def test_against_explicit_loops(self):
        X, mask, wins = self.X, self.mask, self.wins
        C, R, F, T = X.shape
        r = sensor.sensor_rdms(X, mask, wins)
        Xw, Wm, _ = sensor.whiten(X, mask)
        iu = np.triu_indices(C, 1)
        for k, w in enumerate(wins):
            P = Xw[:, :, :, w["i0"]:w["i1"]].reshape(C, R, -1).astype(np.float64)
            nf = P.shape[2]
            D = np.zeros(iu[0].size)
            for p_, (i, j) in enumerate(zip(*iu)):
                acc, n = 0.0, 0
                for a in range(R):
                    for b in range(R):
                        if a != b and mask[i, a] and mask[j, a] and mask[i, b] and mask[j, b]:
                            acc += (P[i, a] - P[j, a]) @ (P[i, b] - P[j, b])
                            n += 1
                D[p_] = acc / n / nf
            np.testing.assert_allclose(r["crossnobis"][k], D, rtol=1e-9, atol=1e-12)
            Mn = np.stack([X[c][mask[c]].mean(0) for c in range(C)])[:, :, w["i0"]:w["i1"]].reshape(C, -1)
            np.testing.assert_allclose(r["correlation"][k], pdist(Mn, metric="correlation"), rtol=1e-9, atol=1e-12)
        # whitening: the residual covariance becomes (close to) the identity up to shrinkage
        self.assertEqual(Wm.shape, (F, F))
        np.testing.assert_allclose(Wm, Wm.T, atol=1e-12)

    def test_noise_only_crossnobis_is_unbiased(self):
        rng = np.random.default_rng(1)                       # TEST data: no condition effect
        X = rng.standard_normal((64, 6, 8, 4))
        r = sensor.sensor_rdms(X, np.ones((64, 6), bool), [{"i0": 0, "i1": 4}])
        d = r["crossnobis"][0]
        self.assertLess(abs(d.mean()), 4 * d.std(ddof=1) / np.sqrt(d.size) + 1e-3)
        self.assertGreater(r["correlation"][0].mean(), 0.5)  # correlation distance of noise is near 1

    def test_input_checks(self):
        with self.assertRaises(ValueError):
            sensor.sensor_rdms(self.X[:63], self.mask[:63], self.wins)
        with self.assertRaises(ValueError):
            sensor.sensor_rdms(self.X, self.mask, self.wins, normalisation="diagonal")
        with self.assertRaises(ValueError):
            sensor.sensor_rdms(self.X, self.mask[:, :2], self.wins)
        with self.assertRaises(ValueError):
            sensor.sensor_rdms(self.X, self.mask, [])

    def test_compare_models(self):
        r = sensor.sensor_rdms(self.X, self.mask, self.wins)
        P = fx.gen_values(64 * 5, fx.SEN["off_pat"]).reshape(64, 5)
        model = pdist(P)
        cov = pdist(fx.gen_values(64 * 2, 777).reshape(64, 2))
        plain = sensor.compare_models(r["crossnobis"], {"m": model})["m"]
        for k in range(2):
            self.assertAlmostEqual(plain[k], spearmanr(r["crossnobis"][k], model).correlation, places=10)
        part = sensor.compare_models(r["crossnobis"], {"m": model}, [cov])["m"]
        for k in range(2):
            Z = np.column_stack([np.ones(2016), rankdata(cov)])
            res = lambda y: y - Z @ np.linalg.lstsq(Z, y, rcond=None)[0]  # noqa: E731
            want = np.corrcoef(res(rankdata(r["crossnobis"][k])), res(rankdata(model)))[0, 1]
            self.assertAlmostEqual(part[k], want, places=10)
        self.assertGreater(plain.mean(), 0.2)                # the TEST data carry the model pattern

    def test_window_helper(self):
        self.assertEqual(sensor.make_windows(10, 4, 3), [{"i0": 0, "i1": 4}, {"i0": 3, "i1": 7}, {"i0": 6, "i1": 10}])

    def test_simulation_convention(self):
        rng = np.random.default_rng(2)
        z = rng.standard_normal((12, 4, 10)).astype(np.float32)
        m = pdist(rng.standard_normal((10, 3)))
        out = sensor.sensor_crossnobis_rho(z, m)
        rho, sh = v3m.sensor_crossnobis(z, [source.model_rank_vector(m)])
        self.assertEqual(out["rho"], rho[0])
        self.assertEqual(out["lw_shrinkage"], sh)


class TestInference(unittest.TestCase):
    def test_signflip_known_answers(self):
        r = inference.signflip_test([0.3, 0.1, 0.2, 0.5, 0.4])
        self.assertEqual(r["p_one_sided"], 1 / 32)
        self.assertEqual(r["n_signs"], 32)
        r = inference.signflip_test([-0.3, -0.1, -0.2, -0.5, -0.4])
        self.assertEqual(r["p_one_sided"], 1.0)
        with self.assertRaises(ValueError):
            inference.signflip_test([0.1, np.nan, 0.2])

    def test_maxstat_threshold(self):
        v = np.arange(100.0)
        self.assertEqual(inference.maxstat_threshold(v), float(np.quantile(v, 0.95)))
        with self.assertRaises(ValueError):
            inference.maxstat_threshold([1.0])

    def test_scoring_on_a_chain(self):
        import scipy.sparse as sp
        n = 10
        adj = sp.diags([np.ones(n - 1), np.ones(n - 1)], [-1, 1]).tocsr()
        g = np.array([0, 1, 5, 2, 0, 0, 3, 4, 0, 0], float)
        sig = g > 0.5
        truth = np.zeros(n, bool)
        truth[1:4] = True
        self.assertEqual(inference.score_clusters(g, sig, adj, truth), ("true_plus_false", 1, 1))
        self.assertEqual(inference.score_clusters(g, np.zeros(n, bool), adj, truth), ("none", 0, 0))
        dgeo = np.abs(np.arange(n) - 2.0) * 3
        pg, pe, pk = inference.peak_error(g, dgeo, dgeo / 2, np.array([2]))
        self.assertEqual((pg, pe, pk), (0.0, 0.0, 2))
        g2 = g.copy()
        g2[7] = 9
        self.assertEqual(inference.peak_error(g2, dgeo, dgeo / 2, np.array([2])), (15.0, 7.5, 7))

    def test_graph_cluster_tests_run(self):
        import scipy.sparse as sp
        rng = np.random.default_rng(3)
        n = 12
        adj = sp.diags([np.ones(n - 1), np.ones(n - 1)], [-1, 1]).tocsr()
        X = rng.standard_normal((8, n))
        X[:, 3:6] += 3.0
        r = inference.cluster_test_graph(X, adj)
        self.assertEqual(r["n_signs"], 256)
        self.assertTrue(any(c["p_fwer"] < 0.05 and set(c["nodes"]) <= {2, 3, 4, 5, 6} for c in r["clusters"]))
        sig, pv, mm = inference.signflip_cluster_test(X, adj)
        self.assertTrue(sig[3:6].all())
        self.assertGreater(inference.estimation(X[:, 4])["d_z"], 1.0)

    def test_exhaustive_limit_is_a_parameter(self):
        import scipy.sparse as sp
        self.assertEqual(inference.SIGNFLIP_MAX_EXHAUSTIVE, 16)
        n = 12
        adj = sp.diags([np.ones(n - 1), np.ones(n - 1)], [-1, 1]).tocsr()
        rng = np.random.default_rng(4)
        X = rng.standard_normal((17, n))
        X[:, 3:6] += 3.0
        with self.assertRaisesRegex(ValueError, r"exhaustive cluster sign-flip test and supports N <= max_exhaustive"):
            inference.signflip_cluster_test(X, adj)                      # 17 > default 16
        with self.assertRaisesRegex(ValueError, r"max_exhaustive = 13"):
            inference.signflip_cluster_test(X[:14], adj, max_exhaustive=13)
        with self.assertRaises(ValueError):
            inference.signflip_cluster_test(X[0], adj)
        for bad in (0, -1, 2.5, True):
            with self.assertRaises(ValueError):
                inference.signflip_test(X[:5, 0], max_exhaustive=bad)
        sig, pv, mm = inference.signflip_cluster_test(X[:14], adj)      # 14 participants: all 16384 sign patterns
        self.assertEqual(sig.shape, (n,))
        self.assertTrue(sig[3:6].all())
        g = inference.cluster_test_graph(X[:14], adj)
        self.assertEqual((g["kind"], g["n_signs"]), ("exhaustive", 2 ** 14))
        g = inference.cluster_test_graph(X[:14], adj, max_exhaustive=13)
        self.assertTrue(g["kind"].startswith("random"))
        self.assertTrue(inference.cluster_test_graph(X, adj)["kind"].startswith("random"))   # 17 > 16
        w = inference.cluster_test_windows(X[:14], max_exhaustive=14)
        self.assertEqual((w["kind"], w["n_signs"]), ("exhaustive", 2 ** 14))
        self.assertEqual(inference.signflip_test(X[:16, 0])["n_signs"], 2 ** 16)
        self.assertTrue(inference.signflip_test(X[:, 0])["kind"].startswith("random"))

    def test_signflip_reproduces_the_paper_n14_result(self):
        fx_n14 = json.loads((HERE / "fixtures" / "paper_n14_h1_signflip.json").read_text())
        self.assertEqual(fx_n14["n"], 14)
        r = inference.signflip_test(fx_n14["per_subject"])
        self.assertEqual(r["kind"], "exhaustive")
        self.assertEqual(r["n_signs"], fx_n14["n_signs"])
        self.assertEqual(r["p_one_sided"], fx_n14["p_one_sided"])
        self.assertAlmostEqual(r["mean"], fx_n14["mean"], delta=1e-15)
        r13 = inference.signflip_test(fx_n14["per_subject"], max_exhaustive=13)  # the analysis functions' own default
        self.assertTrue(r13["kind"].startswith("random"))


class TestExperimental(unittest.TestCase):
    def test_every_helper_warns(self):
        X, mask, wins = fx.sensor_data()
        with self.assertWarns(experimental.ExperimentalWarning):
            experimental.joint_whitened_data(np.zeros((2, 3)), np.zeros((4, 3)))
        with self.assertWarns(experimental.ExperimentalWarning):
            experimental.distance_sum_fusion([np.ones(3), np.ones(3)], [2, 3])
        with self.assertWarns(experimental.ExperimentalWarning):
            experimental.fusion_rdms([X[:, :, :2], X[:, :, 2:]], mask, wins)

    def test_distance_sum_fusion_equals_block_whitened_joint_crossnobis(self):
        X, mask, wins = fx.sensor_data()
        A, B = X[:, :, :2], X[:, :, 2:]                      # two TEST "modalities"
        Aw, _, _ = sensor.whiten(A, mask)
        Bw, _, _ = sensor.whiten(B, mask)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", experimental.ExperimentalWarning)
            fused, raws, nf = experimental.fusion_rdms([Aw, Bw], mask, wins)
            joint = experimental.joint_whitened_data(Aw, Bw, axis=2)
            again = experimental.distance_sum_fusion([raws[0][0], raws[1][0]], [nf[0][0], nf[1][0]])
        ref, _ = v3rc.crossnobis_windows(joint, mask, wins)  # per-feature normalised over the joint features
        np.testing.assert_allclose(fused, ref, rtol=1e-12, atol=1e-14)
        np.testing.assert_allclose(again, fused[0], rtol=1e-12, atol=1e-14)

    def test_fusion_input_checks(self):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", experimental.ExperimentalWarning)
            with self.assertRaises(ValueError):
                experimental.distance_sum_fusion([np.ones(3)], [2])
            with self.assertRaises(ValueError):
                experimental.distance_sum_fusion([np.ones(3), np.ones(4)], [2, 2])
            with self.assertRaises(ValueError):
                experimental.distance_sum_fusion([np.ones(3), np.ones(3)], [2, 0])


class TestCrossLanguageFixture(unittest.TestCase):
    def test_fixture_is_current(self):
        stored = json.loads(FIXTURE.read_text())
        fresh = fx.build()
        self.assertEqual(stored["source"]["neighbourhoods_1based"], fresh["source"]["neighbourhoods_1based"])
        for part in ("source", "sensor"):
            for k, v in fresh[part]["expected"].items():
                np.testing.assert_allclose(np.asarray(stored[part]["expected"][k], float), np.asarray(v, float),
                                           rtol=1e-10, atol=1e-13, err_msg=f"{part}/{k}")
        np.testing.assert_allclose(stored["source"]["model_rdm"], fresh["source"]["model_rdm"], rtol=1e-11)

    def test_stale_fixture_would_be_detected(self):
        stored = json.loads(FIXTURE.read_text())
        bad = list(stored["source"]["expected"]["M1"])
        bad[0] += 1e-3
        with self.assertRaises(AssertionError):
            np.testing.assert_allclose(bad, fx.build()["source"]["expected"]["M1"], rtol=1e-10, atol=1e-13)


if __name__ == "__main__":
    unittest.main(verbosity=2)
