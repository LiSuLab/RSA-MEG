# Validation, RSA-MEEG 0.3

## Byte identity of the analysis functions

`python/rsa_meeg/v3core/MANIFEST_v3core.json` lists each analysis module of the paper with its size, md5 and sha256, its copy in `reproducibility/v3/` and the path of the file that was run. Check all three from the repository root:

```bash
PYTHONPATH=python python -c "import rsa_meeg; r = rsa_meeg.integrity.verify_v3core(repo_root='.'); print(r['all_identical'], r['n_files'])"
```

`python/tests/test_v03.py` runs the same check, compares against the run files when the environment variable `RSA_MEEG_V3_ORIGINALS` names the analysis folder, and confirms that a changed or missing file is reported.

## Python tests

```bash
python -m unittest discover -s python/tests -t python/tests -v
```

`python/tests/test_v03.py` covers the 0.3 interface:

- **Shipped EEG default.** A test pins the released value `M2d` of the EEG constant, the decision of Experiment A, and checks that an EEG searchlight without `method` uses it.
- **Defaults.** Each EEG value (`pending`, `M1`, `M2d`, `undetermined`, `tie`) gives the documented method or `EEGMethodRequired`; an explicit M2e (crossnobis without normalisation) is accepted for both modalities and equals the analysis function's M2e map, while full normalisation and unknown methods are refused in source space; the generated table equals `docs/defaults_table.json` and the block in `docs/DEFAULTS.md`; the MATLAB constants equal the Python constants; the EEG default is one line, and changing that line in a copy of the package switches the EEG default in a fresh interpreter.
- **Source-space searchlights.** The interface output equals direct calls of the analysis functions bit for bit; U1, U3, M1 and M2d equal explicit loop implementations of their definitions on TEST data without ties; inputs with the wrong shape, too few repetitions or non-finite values are refused.
- **Sensor and ROI RDMs.** The interface output equals direct calls of the analysis functions; crossnobis and correlation distances equal explicit loops over repetition pairs, with masked epochs; crossnobis on noise alone is centred on zero; `compare_models` equals partial Spearman computed with `scipy`.
- **Inference and experimental helpers.** The inference functions give the known answers of small TEST cases (sign-flip p-values, max-statistic thresholds, cluster outcomes, peak localisation error, a graph cluster test); the exact sign-flip test reproduces a group result of the paper with 14 participants (`python/tests/fixtures/paper_n14_h1_signflip.json`, copied from the paper's result file), and `max_exhaustive` sets where the tests switch from every sign pattern to random patterns; distance-sum fusion equals crossnobis on the stacked block-whitened data; every experimental helper emits `ExperimentalWarning`.
- **Cross-language fixture.** `python/tests/fixtures/v03_cross_language.json` holds the generator parameters of the TEST data and the expected outputs of the interface; the test recomputes them and confirms the stored file is current.

`python/tests/test_rsa_meeg_python.py` covers the 0.2 Python modules.

## MATLAB tests

```matlab
results = run_tests;
```

`tests/test_v03_defaults.m` checks the MATLAB defaults, the exact sign-flip test `rsa_meeg.signflip_test` (the same paper result with 14 participants, known answers and limits), the released EEG value `M2d` (an EEG `rsa_meeg.source_searchlight` call without `'Method'` equals the explicit `'Method','M2d'` call), the error identifiers of `rsa_meeg.source_method`, the one-line EEG switch, the equality of `rsa_meeg.defaults_table` with `docs/defaults_table.json`, and the experimental warning. It regenerates the TEST data of the cross-language fixture with the same integer generator and compares `rsa_meeg.source_searchlight` (U1, U3, M1, M2d) and `rsa_meeg.sensor_rdms` (crossnobis, correlation, Ledoit-Wolf shrinkage) with the Python output, within tolerances stated in the test. The other files in `tests/` cover the 0.2 MATLAB functions.

## TEST data

All numbers in the tests and the fixture are synthetic (TEST data from fixed integer generators or seeded random numbers). They check the code; the scientific results are in the paper and in `reproducibility/v3/`.
