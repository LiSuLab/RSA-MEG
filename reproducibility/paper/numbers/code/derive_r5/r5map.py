"""r5map.py -- EXEC-PIPE 2026-12-09 (E6/E7 MEG extension, registry batch R5). The one rule that names the R5 key of a
printed real-data key. Used by the N = 14 figure runner (run_m14.py), mirrored by the MATLAB helper r5k.m, and used by
make_r5_spec.py when the R5 spec and the old -> new mapping are written. Returns None when the key keeps its old name
(its number does not come from the N = 14 tree). Keys may carry the token prefix 'num:'; the R5 key never does.

  num:results_remote/real/group/<stem>.json:<a>/<b>/...   -> real.<stem>.<a>.<b>...      (stem in TREE_GROUP)
  num:results_remote/real/qc/dvc13_diag_presence.json:... -> real.dvc13.<a>.<b>...
  num:manuscript/derived/<x>_derived.json:values/<K>/value -> real.<x>.<K>                (x = q3, main, methods)
  num:manuscript/supp/derived/supp_derived.json:values/<K>/value -> real.supp.<K>
  expC.dvc18.<rest>                                        -> real.dvc18.<rest>
  expC.<rest>                                              -> real.expC.<rest>   (not expC.appx/appx1/design)
  chk.fig.{fig1d,fig4c,maxwell}.<rest>                     -> real.fig.{...}.<rest>
Segments: characters outside [A-Za-z0-9_+~-] become '~' (v4 key grammar)."""
import re

TREE_GROUP = ("group_sensor", "group_sensor_sl", "group_fig3b", "group_fusion", "group_c4", "group_source",
              "group_srcregr", "group_theory_models")
DERIVED = {"manuscript/derived/q3_derived.json": "q3", "manuscript/derived/main_derived.json": "main",
           "manuscript/derived/methods_derived.json": "methods", "manuscript/supp/derived/supp_derived.json": "supp"}
DVC13 = "results_remote/real/qc/dvc13_diag_presence.json"
FIG_CHK = ("chk.fig.fig1d.", "chk.fig.fig4c.", "chk.fig.maxwell.")
EXPC_FROZEN = ("expC.appx.", "expC.appx1.", "expC.design.")  # frozen appendix values: not from the N = 14 tree
_BAD = re.compile(r"[^A-Za-z0-9_+~-]")


def seg(s):
    return _BAD.sub("~", str(s))


def split_v3(key):
    """('<file rel to v3>', '<json path string>') of a v3 num key, or None."""
    body = key[4:] if key.startswith("num:") else key
    if not (body.startswith("results_remote/") or body.startswith("manuscript/")):
        return None
    f, sep, jp = body.rpartition(":")
    return (f, jp) if sep else None


def r5_key(key):
    if key.startswith("real."):
        return key
    v3 = split_v3(key)
    if v3:
        f, jp = v3
        m = re.fullmatch(r"results_remote/real/group/(\w+)\.json", f)
        if m and m.group(1) in TREE_GROUP:
            return "real." + m.group(1) + "." + ".".join(seg(x) for x in jp.split("/"))
        if f == DVC13:
            return "real.dvc13." + ".".join(seg(x) for x in jp.split("/"))
        if f in DERIVED:
            parts = jp.split("/")
            if len(parts) != 3 or parts[0] != "values" or parts[2] != "value":
                raise ValueError(f"derived key outside values/<K>/value: {key}")
            return f"real.{DERIVED[f]}.{seg(parts[1])}"
        return None
    body = key[4:] if key.startswith("num:") else key
    if body.startswith("expC.dvc18."):
        return "real.dvc18." + body[len("expC.dvc18."):]
    if body.startswith("expC.") and not body.startswith(EXPC_FROZEN):
        return "real." + body
    if body.startswith(FIG_CHK):
        return "real.fig." + body[len("chk.fig."):]
    return None


def mapped(key):
    """The key a figure or ledger should carry: the R5 key when there is one, else the key unchanged."""
    k = r5_key(key)
    return k if k is not None else key


def _selftest():  # TEST keys only
    assert r5_key("num:results_remote/real/group/group_sensor.json:n_meg") == "real.group_sensor.n_meg"
    assert r5_key("num:results_remote/real/group/group_sensor.json:hypotheses/H1/olc/crossnobis/p") == \
        "real.group_sensor.hypotheses.H1.olc.crossnobis.p"
    assert r5_key("num:manuscript/derived/q3_derived.json:values/h1_npos/value") == "real.q3.h1_npos"
    assert r5_key("num:manuscript/supp/derived/supp_derived.json:values/x_1/value") == "real.supp.x_1"
    assert r5_key("expC.fusion.G.mean") == "real.expC.fusion.G.mean"
    assert r5_key("num:expC.dvc18.example_listener") == "real.dvc18.example_listener"
    assert r5_key("chk.fig.fig4c.sites.right") == "real.fig.fig4c.sites.right"
    assert r5_key("chk.fig.maxwell.n_runs") == "real.fig.maxwell.n_runs"
    assert r5_key("chk.sim.p3.HG.n") is None
    assert r5_key("num:expC.appx.pre_gate.smoke_C_E10.qc.subset_32.n_channels") is None
    assert r5_key("num:results_remote/real/group/group_e17.json:n") is None
    assert r5_key("num:results_remote/cohort_upstream/cohort_md_facts.json:a/b") is None
    assert r5_key("num:results_remote/real/group/group_sensor_sl.json:grad/A1/H1/clusters/0/p_fwer") == \
        "real.group_sensor_sl.grad.A1.H1.clusters.0.p_fwer"
    assert r5_key("num:results_remote/real/group/group_theory_models.json:C_layer_latency/ci95/0") == \
        "real.group_theory_models.C_layer_latency.ci95.0"
    assert seg("GE-G") == "GE-G" and seg("a b.c") == "a~b~c"
    assert r5_key("real.x.y") == "real.x.y"
    return True


if __name__ == "__main__":
    print("r5map selftest:", _selftest())
