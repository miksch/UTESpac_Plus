"""IRGA gas diagnostic modes (``diagnosticTest.gasDiagnosticMode``).

``"mean"`` rejects a period whose mean ``irgaGasDiag`` word reaches
``meanGasDiagnosticLimit``, so a single flagged sample rejects it;
``"sample"`` sets H2O and CO2 to NaN at the flagged samples and at the
samples whose signal strength drops below its period median minus
``sampleSignalMargin`` or below ``minSampleSignal``, pads every masked
run by ``gasMaskPadSeconds``, and rejects LE and Fc of a period above
``maxGasDiagnosticPercent`` or when the gas covariances change by more
than ``gasMaskStabilityLimit`` as the mask widens by
``gasMaskStabilityBuffer``. The LI-7500 branch (``LiGasDiag``) keeps its
mean test in both modes.

Unless a test sets it, ``gasMaskPadSeconds`` is 0 so that the masks of
the first tests are exactly the flagged samples.
"""

import json
import warnings

import netCDF4
import numpy as np
import pytest
import xarray as xr

from utespac import stages
from utespac.export_hf import write_hf
from utespac.flux import engine
from utespac.flux.levels import build_level
from utespac.flux.reference import reference_state
from utespac.model import TIME_HF, Run, Sensor, Sensors, to_datetime64
from utespac.run_config import QCConfig

FS = 1.0                   # [Hz]
N = 86400                  # one day -> 48 periods of 1800 samples
PER = 1800
T0_DATENUM = 738000.0
Z, ZL = 8.0, 3.0           # [m] IRGASON; CSAT3 + LI-7500
ONE_FLAGGED = 10           # period with one flagged sample (0.056 %)
MANY_FLAGGED = 20          # period with 20 flagged samples (1.11 %)
DROPOUT = 30               # period with an 11-sample dropout flagged only at its edges
NAN_WORDS = 40             # period with NaN words over NaN gas samples (not counted)
NAN_WORDS_LIVE = 41        # period with NaN words over finite gas samples (counted)
TEMPLATE = {"u": "Ux_*", "v": "Uy_*", "w": "Uz_*", "Tson": "T_Sonic_*",
            "irgaH2O": "H2O_*", "irgaCO2": "CO2_*", "irgaGasDiag": "gas_diag_*",
            "irgaH2OsigStrength": "H2Osig_*", "irgaCO2sigStrength": "CO2sig_*",
            "LiH2O": "LiH2O_*", "LiCO2": "LiCO2_*", "LiGasDiag": "Li_gas_diag_*"}
SONIC = ("Ux", "Uy", "Uz", "T_Sonic")


def _sonic(rng, hn):
    w = rng.normal(0, 0.2, N)
    return w, {f"Ux_{hn}": 2.0 + rng.normal(0, 0.3, N), f"Uy_{hn}": rng.normal(0, 0.3, N),
               f"Uz_{hn}": w, f"T_Sonic_{hn}": 25.0 + 0.5 * w + rng.normal(0, 0.05, N)}


def _irga_columns():
    rng = np.random.default_rng(7)
    w, cols = _sonic(rng, f"{Z:g}")
    diag = np.zeros(N)
    flagged = [ONE_FLAGGED * PER + 700]
    flagged += list(MANY_FLAGGED * PER + 100 + 50 * np.arange(20))
    diag[flagged] = [65537] + [131073, 196609] * 10
    cols.update({f"H2O_{Z:g}": 10.0 + 0.5 * w + rng.normal(0, 0.02, N),
                 f"CO2_{Z:g}": 700.0 - 2.0 * w + rng.normal(0, 0.1, N),
                 f"gas_diag_{Z:g}": diag})
    return cols, diag != 0


def _li_columns():
    rng = np.random.default_rng(8)
    w, cols = _sonic(rng, f"{ZL:g}")
    diag = np.full(N, 250.0)
    diag[ONE_FLAGGED * PER + 700] = 100.0      # one weak-signal word; the mean stays above 220
    cols.update({f"LiH2O_{ZL:g}": 600.0 + 20.0 * w + rng.normal(0, 1.0, N),
                 f"LiCO2_{ZL:g}": 16.0 - 0.05 * w + rng.normal(0, 0.01, N),
                 f"Li_gas_diag_{ZL:g}": diag})
    return cols


def _dropout_columns():
    """IRGASON columns with signal strength, an edge-flagged dropout and NaN words.

    Period ``DROPOUT`` holds an 11-sample obstruction: H2O and CO2 fall to
    1 g m-3 and 600 mg m-3 and both signal strengths to 0.4, while the
    diagnostic word is non-zero only at the first and last sample.
    """
    cols, bad = _irga_columns()
    rng = np.random.default_rng(9)
    span = DROPOUT * PER + 400 + np.arange(11)
    cols[f"H2O_{Z:g}"][span] = 1.0
    cols[f"CO2_{Z:g}"][span] = 600.0
    cols[f"gas_diag_{Z:g}"][span[[0, -1]]] = [65537, 196609]
    for gas, level in (("H2O", 0.94), ("CO2", 0.96)):
        sig = level + rng.normal(0, 0.001, N)
        sig[span] = 0.4
        cols[f"{gas}sig_{Z:g}"] = sig
    dead = NAN_WORDS * PER + 300 + np.arange(5)
    for name in (f"H2O_{Z:g}", f"CO2_{Z:g}", f"gas_diag_{Z:g}"):
        cols[name][dead] = np.nan
    live = NAN_WORDS_LIVE * PER + 300 + np.arange(3)
    cols[f"gas_diag_{Z:g}"][live] = np.nan
    masked = bad.copy()
    masked[span] = masked[dead] = masked[live] = True
    return cols, span, masked


_FIELDS = [("Li_gas_diag_", "LiGasDiag"), ("LiH2O_", "LiH2O"), ("LiCO2_", "LiCO2"),
           ("H2Osig_", "irgaH2OsigStrength"), ("CO2sig_", "irgaCO2sigStrength"),
           ("gas_diag_", "irgaGasDiag"), ("H2O_", "irgaH2O"), ("CO2_", "irgaCO2"),
           ("T_Sonic_", "Tson"), ("Ux_", "u"), ("Uy_", "v"), ("Uz_", "w")]


def _run(columns, mode, save_raw=False, **diag):
    t64 = to_datetime64(T0_DATENUM + np.arange(N) / (FS * 86400.0))
    ds = xr.Dataset({name: (TIME_HF, np.array(x, dtype=float)) for name, x in columns.items()},
                    coords={TIME_HF: t64})
    ds.attrs["scan_hz"] = FS
    sensors = Sensors()
    for name in columns:
        prefix, field = next((p, f) for p, f in _FIELDS if name.startswith(p))
        sensors.append(Sensor(field, "X_1s", name, float(name[len(prefix):]), 0.0, 1, None))
    labels = ["TIMESTAMP"] + list(columns)
    info = {**QCConfig().to_info(), "avgPer": 30, "siteElevation": 0.0, "qRef": 10.0,
            "saveRawConditionedData": save_raw, "detrendingFormat": "constant",
            "PF": {"globalCalculation": "local"}}
    info["diagnosticTest"] = {**info["diagnosticTest"], "gasDiagnosticMode": mode,
                              "gasMaskPadSeconds": 0.0, **diag}
    # The MAD despike leaves a lone non-zero word in an all-zero diag column
    # (MAD = 0); the sigma despike would interpolate it away.
    info["spikeTest"] = {**info["spikeTest"], "method": "mad", "madThreshold": 7.0}
    run = Run(site=info, sensors=sensors, table_names=["X_1s"],
              headers={"X_1s": (labels, [None] * len(labels))}, tables={"X_1s": ds})
    stages.condition(run, TEMPLATE)
    stages.average(run)
    stages.rotate(run)
    return run


def _level(run):
    return build_level(run, 0, reference_state(run), N // PER, "u")


@pytest.fixture(scope="module")
def irga():
    cols, bad = _irga_columns()
    return cols, bad, _run(cols, "mean"), _run(cols, "sample")


def test_mean_mode_rejects_one_flagged_sample(irga):
    cols, bad, mean_run, _ = irga
    lev = _level(mean_run)
    assert lev.h2o_flag[ONE_FLAGGED] and lev.co2_flag[ONE_FLAGGED]
    assert not lev.h2o_flag[ONE_FLAGGED - 1] and not lev.co2_flag[ONE_FLAGGED - 1]
    assert lev.gas_diag_frac is None
    assert not np.isnan(mean_run.tables["X_1s"][f"H2O_{Z:g}"].values).any()
    qc = stages.flux(mean_run).products
    le = qc["latent_heat"]["LE_wpl_pf"].sel(height=Z).values
    assert np.isnan(le[ONE_FLAGGED]) and np.isfinite(le[ONE_FLAGGED - 1])
    assert "gas_diag_frac" not in qc["flux_qc"]


def test_sample_mode_masks_exactly_the_flagged_gas_samples(irga):
    cols, bad, mean_run, sample_run = irga
    hf = sample_run.tables["X_1s"]
    for gas in ("H2O", "CO2"):
        np.testing.assert_array_equal(np.isnan(hf[f"{gas}_{Z:g}"].values), bad)
        keep = ~bad
        np.testing.assert_array_equal(hf[f"{gas}_{Z:g}"].values[keep],
                                      mean_run.tables["X_1s"][f"{gas}_{Z:g}"].values[keep])
    for kind in SONIC:
        np.testing.assert_array_equal(hf[f"{kind}_{Z:g}"].values,
                                      mean_run.tables["X_1s"][f"{kind}_{Z:g}"].values)
    lev = _level(sample_run)
    assert not lev.h2o_flag[ONE_FLAGGED] and not lev.co2_flag[ONE_FLAGGED]
    np.testing.assert_array_equal(lev.rot_flag, _level(mean_run).rot_flag)


def test_sample_mode_keeps_one_and_rejects_above_the_limit(irga):
    _, _, _, sample_run = irga
    lev = _level(sample_run)
    assert lev.h2o_flag[MANY_FLAGGED] and lev.co2_flag[MANY_FLAGGED]
    expected = np.zeros(48)
    expected[ONE_FLAGGED], expected[MANY_FLAGGED] = 1 / PER, 20 / PER
    np.testing.assert_allclose(lev.gas_diag_frac, expected)
    products = stages.flux(sample_run).products
    le = products["latent_heat"]["LE_wpl_pf"].sel(height=Z).values
    fc = products["co2_flux"]["Fc_wpl_pf"].sel(height=Z).values
    assert np.isfinite(le[ONE_FLAGGED]) and np.isfinite(fc[ONE_FLAGGED])
    assert np.isnan(le[MANY_FLAGGED]) and np.isnan(fc[MANY_FLAGGED])
    np.testing.assert_allclose(products["flux_qc"]["gas_diag_frac"].sel(height=Z).values,
                               expected)


def test_sample_mode_limit_is_configurable(irga):
    cols, _, _, _ = irga
    lev = _level(_run(cols, "sample", maxGasDiagnosticPercent=2.0))
    assert not lev.h2o_flag[MANY_FLAGGED]
    lev = _level(_run(cols, "sample", maxGasDiagnosticPercent=0.05))
    assert lev.h2o_flag[ONE_FLAGGED]


@pytest.fixture(scope="module")
def dropout():
    cols, span, masked = _dropout_columns()
    return cols, span, masked, _run(cols, "mean"), _run(cols, "sample")


def test_sample_mode_masks_the_dropout_interior_by_signal_strength(dropout):
    cols, span, masked, mean_run, sample_run = dropout
    hf = sample_run.tables["X_1s"]
    for gas in ("H2O", "CO2"):
        np.testing.assert_array_equal(np.isnan(hf[f"{gas}_{Z:g}"].values), masked)
    for kind in SONIC:
        np.testing.assert_array_equal(hf[f"{kind}_{Z:g}"].values,
                                      mean_run.tables["X_1s"][f"{kind}_{Z:g}"].values)
    edges_only = _run(cols, "sample", minSampleSignal=0.0,
                      sampleSignalMargin=1.0).tables["X_1s"][f"H2O_{Z:g}"].values
    assert np.isnan(edges_only[span[[0, -1]]]).all()
    assert np.isfinite(edges_only[span[1:-1]]).all()


def test_sample_mode_fraction_counts_every_masked_sample(dropout):
    _, _, _, _, sample_run = dropout
    lev = _level(sample_run)
    expected = np.zeros(48)
    expected[ONE_FLAGGED], expected[MANY_FLAGGED] = 1 / PER, 20 / PER
    expected[DROPOUT], expected[NAN_WORDS_LIVE] = 11 / PER, 3 / PER
    np.testing.assert_allclose(lev.gas_diag_frac, expected)
    assert not lev.h2o_flag[DROPOUT] and not lev.co2_flag[DROPOUT]
    assert not lev.h2o_flag[NAN_WORDS]


DIP = 35                   # period with a 6-sample signal dip above 0.7, word zero
STAB_BAD = 25              # period whose gas data next to a flagged sample are biased
STAB_ZERO = 26             # period with near-zero w'h2o' and a flagged sample
STAB_CO2 = 27              # period whose CO2 data next to a flagged sample are biased


def _dip_columns():
    """Dropout columns plus a shallow signal dip the word does not flag.

    In period ``DIP`` both signal strengths fall 0.05 below their level
    (to 0.89 and 0.91, above the 0.7 floor) for 6 samples while the word
    stays zero.
    """
    cols, span, masked = _dropout_columns()
    dip = DIP * PER + 500 + np.arange(6)
    for gas in ("H2O", "CO2"):
        cols[f"{gas}sig_{Z:g}"][dip] -= 0.05
    masked = masked.copy()
    masked[dip] = True
    return cols, dip, masked


def test_relative_signal_mask_catches_a_dip_above_the_floor():
    cols, dip, masked = _dip_columns()
    hf = _run(cols, "sample").tables["X_1s"]
    for gas in ("H2O", "CO2"):
        np.testing.assert_array_equal(np.isnan(hf[f"{gas}_{Z:g}"].values), masked)
    wide = _run(cols, "sample", sampleSignalMargin=0.1).tables["X_1s"][f"H2O_{Z:g}"].values
    assert np.isfinite(wide[dip]).all()
    assert (cols[f"H2Osig_{Z:g}"][dip] > 0.7).all()


FLOOR = 15                 # period whose signal level sits just above the 0.7 floor


def _floor_columns():
    """IRGASON columns whose signal strength probes the absolute floor alone.

    Both signal strengths are 0.94 outside period ``FLOOR`` and 0.71 inside
    it, so the period median there is 0.71 and the margin rule masks only
    below 0.688. Four samples of ``FLOOR`` drop to 0.695, below the floor
    but above the margin, and four to 0.705, above both.
    """
    cols, bad = _irga_columns()
    below = FLOOR * PER + 300 + np.arange(4)
    above = FLOOR * PER + 900 + np.arange(4)
    for gas in ("H2O", "CO2"):
        sig = np.full(N, 0.94)
        sig[FLOOR * PER:(FLOOR + 1) * PER] = 0.71
        sig[below], sig[above] = 0.695, 0.705
        cols[f"{gas}sig_{Z:g}"] = sig
    masked = bad.copy()
    masked[below] = True
    return cols, below, above, masked


def test_absolute_signal_floor_masks_below_it_where_the_margin_does_not():
    cols, _, _, masked = _floor_columns()
    assert 0.71 - QCConfig().to_info()["diagnosticTest"]["sampleSignalMargin"] < 0.695
    hf = _run(cols, "sample").tables["X_1s"]
    for gas in ("H2O", "CO2"):
        np.testing.assert_array_equal(np.isnan(hf[f"{gas}_{Z:g}"].values), masked)


@pytest.mark.parametrize("nan_words, n_warn", [
    (slice(0, 0), 0), (slice(0, PER), 0), (slice(None), 1),
], ids=["logged", "one-period-missing", "unlogged"])
def test_unlogged_word_warns_once_per_table(irga, nan_words, n_warn):
    cols = dict(irga[0])
    word = np.array(cols[f"gas_diag_{Z:g}"], dtype=float)
    word[nan_words] = np.nan
    cols[f"gas_diag_{Z:g}"] = word
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        run = _run(cols, "sample")
    hits = [w for w in seen if "irgaGasDiag is NaN at every sample" in str(w.message)]
    assert len(hits) == n_warn
    assert sum("every gas sample there is masked" in m for m in run.warnings) == n_warn
    if n_warn:
        assert f"table X_1s at {Z:g} m" in str(hits[0].message)
        assert np.isnan(run.tables["X_1s"][f"H2O_{Z:g}"].values).all()


def test_padding_widens_every_masked_run_and_counts_after_padding(dropout):
    cols, span, masked, _, _ = dropout
    run = _run(cols, "sample", gasMaskPadSeconds=2.0)       # 2 samples at 1 Hz
    gap = NAN_WORDS * PER + 300 + np.arange(5)
    expect = stages._dilate(np.where(np.isin(np.arange(N), gap), False, masked), 2)
    expect[gap] = True
    hf = run.tables["X_1s"]
    for gas in ("H2O", "CO2"):
        np.testing.assert_array_equal(np.isnan(hf[f"{gas}_{Z:g}"].values), expect)
    assert np.isfinite(hf[f"H2O_{Z:g}"].values[gap[[0, -1]] + [-1, 1]]).all()
    lev = _level(run)
    frac = np.zeros(48)
    frac[ONE_FLAGGED], frac[MANY_FLAGGED] = 5 / PER, 100 / PER
    frac[DROPOUT], frac[NAN_WORDS_LIVE] = 15 / PER, 7 / PER
    np.testing.assert_allclose(lev.gas_diag_frac, frac)
    assert not lev.h2o_flag[ONE_FLAGGED] and not lev.h2o_flag[DROPOUT]
    assert lev.h2o_flag[MANY_FLAGGED]
    half = _level(_run(cols, "sample", gasMaskPadSeconds=0.5))  # ceil(0.5) = 1 sample
    assert half.gas_diag_frac[DROPOUT] == pytest.approx(13 / PER)


def _stability_columns():
    """IRGASON columns with two periods that probe the mask stability test.

    In period ``STAB_BAD`` the 25 samples after a lone flagged sample hold
    w = 0.6 m s-1 with H2O 0.6 g m-3 above its level, a bias inside the
    widening of ``STAB_BUFFER`` seconds; the run is longer than
    ``maxConsecutiveOutliers``, so the despike keeps it. In period
    ``STAB_ZERO`` H2O is uncorrelated with w apart from a weak bias of the
    same shape, so its w'h2o' is near zero. In period ``STAB_CO2`` the
    samples after a lone flagged sample hold w = 0.6 m s-1 with CO2 at
    701.2 mg m-3, opposite to its w-correlated level, while H2O keeps its
    series, so only w'co2' depends on the mask width.
    """
    cols, _ = _irga_columns()
    rng = np.random.default_rng(11)
    w, h2o, diag = cols[f"Uz_{Z:g}"], cols[f"H2O_{Z:g}"], cols[f"gas_diag_{Z:g}"]
    co2 = cols[f"CO2_{Z:g}"]
    s = STAB_CO2 * PER + 900
    diag[s] = 65537
    w[s + 1:s + 26] = 0.6
    co2[s + 1:s + 26] = 701.2
    s = STAB_BAD * PER + 900
    diag[s] = 65537
    w[s + 1:s + 26] = 0.6
    h2o[s + 1:s + 26] = 10.6
    z = STAB_ZERO * PER + np.arange(PER)
    h2o[z] = 10.0 + rng.normal(0, 0.02, PER)
    s = STAB_ZERO * PER + 900
    diag[s] = 65537
    w[s + 1:s + 26] = 0.6
    h2o[s + 1:s + 26] = 10.05
    return cols


STAB_BUFFER = 30.0         # [s] stability widening of the stability fixture


@pytest.fixture(scope="module")
def stability():
    cols = _stability_columns()
    run = _run(cols, "sample", gasMaskStabilityBuffer=STAB_BUFFER)
    return cols, run, stages.flux(run).products


def _qc(products, key):
    return products["flux_qc"][key].sel(height=Z).values


def test_stability_keeps_a_record_whose_flux_ignores_the_mask_width(stability):
    _, run, products = stability
    rel_h2o, rel_co2 = _qc(products, "gas_mask_rel_h2o"), _qc(products, "gas_mask_rel_co2")
    assert rel_h2o[ONE_FLAGGED] <= 0.05 and rel_co2[ONE_FLAGGED] <= 0.05
    assert _qc(products, "gas_reject")[ONE_FLAGGED] == 0
    assert np.isnan(rel_h2o[ONE_FLAGGED - 1]) and _qc(products, "gas_reject")[ONE_FLAGGED - 1] == 0
    assert _qc(products, "gas_reject")[MANY_FLAGGED] in (1, 3)
    le = products["latent_heat"]["LE_wpl_pf"].sel(height=Z).values
    assert np.isfinite(le[ONE_FLAGGED])


def test_stability_rejects_a_record_whose_flux_depends_on_the_mask_width(stability):
    cols, run, products = stability
    assert _qc(products, "gas_mask_rel_h2o")[STAB_BAD] > 0.05
    assert _qc(products, "gas_reject")[STAB_BAD] == 2
    assert _qc(products, "gas_diag_frac")[STAB_BAD] == pytest.approx(1 / PER)
    lev = _level(run)
    assert lev.h2o_flag[STAB_BAD]
    assert not lev.rot_flag[STAB_BAD] and not lev.Ts_flag[STAB_BAD]
    le = products["latent_heat"]["LE_wpl_pf"].sel(height=Z).values
    fc = products["co2_flux"]["Fc_wpl_pf"].sel(height=Z).values
    hb = products["sensible_heat"]["H_buoyancy_pf"].sel(height=Z).values
    tau = products["momentum"]["Tau_pf"].sel(height=Z).values
    assert np.isnan(le[STAB_BAD]) and np.isnan(fc[STAB_BAD])
    assert np.isfinite(hb[STAB_BAD]) and np.isfinite(tau[STAB_BAD])
    loose = stages.flux(_run(cols, "sample", gasMaskStabilityBuffer=STAB_BUFFER,
                             gasMaskStabilityLimit=0.5)).products
    assert _qc(loose, "gas_reject")[STAB_BAD] == 0
    assert np.isfinite(loose["latent_heat"]["LE_wpl_pf"].sel(height=Z).values[STAB_BAD])


def test_stability_guards_a_near_zero_covariance(stability):
    cols, run, products = stability
    h2o = run.tables["X_1s"][f"H2O_{Z:g}"].values
    w = cols[f"Uz_{Z:g}"]
    a, s = STAB_ZERO * PER, STAB_ZERO * PER + 900
    keep = np.ones(PER, dtype=bool)
    cov0 = stages._cov(w[a:a + PER], h2o[a:a + PER], keep)
    keep[s - 30 - a:s + 31 - a] = False
    cov1 = stages._cov(w[a:a + PER], h2o[a:a + PER], keep)
    assert abs(cov1 - cov0) / abs(cov0) > 0.5
    assert _qc(products, "gas_mask_rel_h2o")[STAB_ZERO] <= 0.05
    assert _qc(products, "gas_reject")[STAB_ZERO] == 0


def _value(products, group, name, period):
    return float(products[group][name].sel(height=Z).values[period])


def test_co2_only_instability_keeps_le_and_h_and_rejects_fc(stability):
    _, run, products = stability
    assert _qc(products, "gas_mask_rel_co2")[STAB_CO2] > 0.05
    assert _qc(products, "gas_mask_rel_h2o")[STAB_CO2] <= 0.05
    assert _qc(products, "gas_reject_co2")[STAB_CO2] == 2
    assert _qc(products, "gas_reject_h2o")[STAB_CO2] == 0
    assert _qc(products, "gas_reject")[STAB_CO2] == 2
    lev = _level(run)
    assert lev.co2_flag[STAB_CO2] and not lev.h2o_flag[STAB_CO2]
    for group, name in (("latent_heat", "LE_wpl_pf"), ("latent_heat", "w_h2o_cov_pf"),
                        ("sensible_heat", "H_pf"), ("sensible_heat", "H_raw")):
        assert np.isfinite(_value(products, group, name, STAB_CO2)), name
    for group, name in (("co2_flux", "Fc_wpl_pf"), ("co2_flux", "w_co2_cov_pf")):
        assert np.isnan(_value(products, group, name, STAB_CO2)), name


def test_h2o_only_instability_keeps_the_co2_gate(stability):
    """The CO2 gate and the CO2-only statistics survive an H2O rejection.

    ``Fc_wpl_pf`` still falls with the H2O, since its WPL terms take
    ``LE_wpl_pf`` and the H2O-corrected ``w'T_air'``.
    """
    _, run, products = stability
    assert _qc(products, "gas_mask_rel_co2")[STAB_BAD] <= 0.05
    assert _qc(products, "gas_reject_h2o")[STAB_BAD] == 2
    assert _qc(products, "gas_reject_co2")[STAB_BAD] == 0
    lev = _level(run)
    assert lev.h2o_flag[STAB_BAD] and not lev.co2_flag[STAB_BAD]
    for group, name in (("co2_flux", "w_co2_cov_pf"), ("co2_flux", "w_co2_cov_raw"),
                        ("sigma", "co2_sigma"), ("skewness", "co2_skew"), ("kurtosis", "co2_kurt"),
                        ("correlation", "w_co2_corr_pf")):
        assert np.isfinite(_value(products, group, name, STAB_BAD)), name
    assert np.isnan(_value(products, "latent_heat", "LE_wpl_pf", STAB_BAD))
    assert np.isnan(_value(products, "co2_flux", "Fc_wpl_pf", STAB_BAD))


def _fc_flag_inputs(monkeypatch, run):
    """The ``co2_flag`` argument of every ``calc_ssitc_flags`` call of a flux run."""
    seen = []
    real = engine.calc_ssitc_flags

    def spy(*args, **kwargs):
        seen.append(bool(args[13]))
        return real(*args, **kwargs)

    monkeypatch.setattr(engine, "calc_ssitc_flags", spy)
    products = stages.flux(run).products
    return np.array(seen), products


def test_h2o_only_rejection_marks_the_wpl_co2_covariance_and_the_fc_flags(monkeypatch):
    """Sample mode: ``w_co2_wpl_cov_pf`` and the Fc quality flags follow
    ``Fc_wpl_pf`` under an H2O-only rejection."""
    run = _run(_stability_columns(), "sample", gasMaskStabilityBuffer=STAB_BUFFER)
    seen, products = _fc_flag_inputs(monkeypatch, run)
    lev = _level(run)
    reject_h2o = _qc(products, "gas_reject_h2o") > 0
    assert reject_h2o[STAB_BAD] and _qc(products, "gas_reject_co2")[STAB_BAD] == 0
    assert np.isnan(_value(products, "co2_flux", "w_co2_wpl_cov_pf", STAB_BAD))
    assert np.isfinite(_value(products, "co2_flux", "w_co2_wpl_cov_pf", ONE_FLAGGED - 1))
    assert len(seen) == len(lev.co2_flag)
    assert seen[STAB_BAD] and not lev.co2_flag[STAB_BAD]
    np.testing.assert_array_equal(seen, lev.co2_flag | reject_h2o)
    assert _qc(products, "Fc_ssitc")[STAB_BAD] == 2
    assert _qc(products, "Fc_ss")[STAB_BAD] == 2


def test_mean_mode_fc_flag_input_is_the_co2_flag(monkeypatch):
    run = _run(_stability_columns(), "mean")
    seen, products = _fc_flag_inputs(monkeypatch, run)
    lev = _level(run)
    assert lev.gas_mask_qc is None
    assert len(seen) == len(lev.co2_flag)
    np.testing.assert_array_equal(seen, lev.co2_flag)


@pytest.mark.parametrize("gas, period", [("h2o", STAB_BAD), ("co2", STAB_CO2)])
def test_statistics_of_a_rejected_gas_are_nan(stability, gas, period):
    _, _, products = stability
    dependent = engine._H2O_DEPENDENT if gas == "h2o" else engine._CO2_DEPENDENT
    other = engine._CO2_DEPENDENT if gas == "h2o" else engine._H2O_DEPENDENT
    checked = 0
    for group, keys in dependent.items():
        for name in keys:
            if group in products and name in products[group]:
                assert np.isnan(_value(products, group, name, period)), (group, name)
                checked += 1
    assert checked > 10
    # w_co2_wpl_cov_pf takes both gases; the CO2 flux flag blanks it under a CO2 rejection
    gated = {("co2_flux", "w_co2_wpl_cov_pf")} if gas == "co2" else set()
    kept = [(g, k) for g, ks in other.items() for k in ks
            if k not in dependent.get(g, ()) and (g, k) not in gated
            and g in products and k in products[g]
            and np.isfinite(_value(products, g, k, ONE_FLAGGED - 1))]
    assert kept
    for group, name in kept:
        assert np.isfinite(_value(products, group, name, period)), (group, name)


def test_kurtosis_follows_skewness_under_gas_rejection(stability):
    """The kurtosis twins of the H2O- and CO2-dependent skewness entries
    are rejected with them, and only with them."""
    _, _, products = stability
    assert engine._H2O_DEPENDENT.get("kurtosis") == ("h2o_kurt", "h2o_wpl_kurt", "co2_wpl_kurt")
    assert engine._CO2_DEPENDENT.get("kurtosis") == ("co2_kurt", "co2_wpl_kurt")
    for name in products["skewness"].data_vars:
        twin = name.replace("_skew", "_kurt")
        np.testing.assert_array_equal(np.isnan(products["kurtosis"][twin].values),
                                      np.isnan(products["skewness"][name].values), err_msg=name)
    assert np.isnan(_value(products, "kurtosis", "h2o_kurt", STAB_BAD))
    assert np.isfinite(_value(products, "kurtosis", "co2_kurt", STAB_BAD))
    assert np.isnan(_value(products, "kurtosis", "co2_kurt", STAB_CO2))
    assert np.isfinite(_value(products, "kurtosis", "h2o_kurt", STAB_CO2))


@pytest.mark.parametrize("mode", ["mean", "sample"])
def test_hf_file_carries_the_gas_mask_in_sample_mode_only(irga, tmp_path, mode):
    cols = irga[0]
    run = stages.flux(_run(cols, mode, save_raw=True, gasMaskPadSeconds=0.6))
    with netCDF4.Dataset(write_hf(run, tmp_path / "x.nc")) as ds:
        attrs = set(ds.ncattrs())
        title = ds.getncattr("title")
        if mode == "sample":
            mask = json.loads(ds.getncattr("gas_mask"))
            assert mask == {"mode": "sample", "min_sample_signal": 0.7,
                            "sample_signal_margin": 0.022, "pad_seconds": 0.6}
            assert "gas_mask" in title
        else:
            assert "gas_mask" not in attrs
            assert title == ("UTESpac high-frequency series "
                             "(rotated, despiked, gap-interpolated)")


def test_li7500_branch_ignores_the_mode():
    cols = _li_columns()
    mean_run, sample_run = _run(cols, "mean"), _run(cols, "sample")
    assert "gas_diag_frac" not in sample_run.flags["X_1s"]
    for name in cols:
        np.testing.assert_array_equal(sample_run.tables["X_1s"][name].values,
                                      mean_run.tables["X_1s"][name].values)
    lev_m, lev_s = _level(mean_run), _level(sample_run)
    np.testing.assert_array_equal(lev_s.h2o_flag, lev_m.h2o_flag)
    np.testing.assert_array_equal(lev_s.co2_flag, lev_m.co2_flag)
    assert lev_s.gas_diag_frac is None
    le_m = stages.flux(mean_run).products["latent_heat"]["LE_wpl_pf"].values
    le_s = stages.flux(sample_run).products["latent_heat"]["LE_wpl_pf"].values
    np.testing.assert_array_equal(le_s, le_m)
