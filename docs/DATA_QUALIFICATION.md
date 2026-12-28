# Scientific data qualification before training

The existing synthetic CSD mixtures have invented driver couplings and relative amplitudes. Keep their numerical estimator scores as stress-fixture evidence only, not seismic noise estimates or calibrated SGWB results.

Use [ET-Instrument reference acquisition and physics](https://github.com/guillaumeboileaupro/ET-Instrument/blob/main/docs/DATA_QUALIFICATION.md) for Homestake (body waves) and Terziet (Rayleigh waves). Preserve native channel metadata, calibration, velocity/displacement distinction, physical bandwidth, windowing and complex CSDs. Independent site/campaign and environmental-condition holdouts are mandatory. A measured pair CSD does not determine a three-interferometer covariance; derive that from the field and mirror coupling geometry and validate PSD.

Use the actual versioned ET curve and constituent detector observable. SGWB injection must be generated from physical Omega_GW, H0 and the normalized geometric overlap, not arbitrary 3e-47 or 4e-47 reference powers. Distinguish population models, signal-only and noise-only ensembles. Compare to the published seismic CSD and Newtonian estimates, the ET design and independent SGWB reference calculations before learning. Quantify identifiability and SNR for realistic parameters, preserve an independent calibration set and use a blind test realization. No synthetic fallback.

**Status: BLOCKED.** The analytic reference model is implemented, but no calibrated seismic campaign, ET curve comparison or physical network covariance is qualified. Explicit numerical fixture mode is not scientific training.

The historical Python evaluation entry points now require the explicit keyword `synthetic_fixture=True` as well as the CLI opt-in. Default scientific evaluation does not run unqualified numerical mixtures.

The [measured Homestake pilot record](https://github.com/guillaumeboileaupro/ET-Instrument/blob/main/docs/results/homestake_pilot_2015-04-15.json) contains four calibrated 100 Hz horizontal channels, 36 nonoverlapping 100-second segments and signed complex pair CSD. It covers one hour, not a full campaign or a three-interferometer covariance.
