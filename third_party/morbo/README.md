# Vendored MORBO core

Source: [facebookresearch/morbo](https://github.com/facebookresearch/morbo),
commit `f0dbd6ac3b478abbf2cb6eeb1f534e9df59a9461`.
See `UPSTREAM.json` for provenance and `LICENSE` for the upstream MIT license.
The four Python files retain the authors' coordinated trust regions, local Gaussian
processes, joint posterior Thompson sampling, hypervolume candidate selection,
shared observations, and trust-region adaptation/restart routines.

Compatibility changes for BoTorch 0.18.1:

- Use package-relative imports, so the vendored code does not shadow an installed
  package named `morbo`.
- Replace the retired `fit_gpytorch_model` entry point with `fit_gpytorch_mll`,
  forwarding the original fitting options through `optimizer_kwargs`; remove an
  unused retired optimizer import.
- Forward those same fitting options to the restart-design GP. Upstream omitted
  them there; this makes the configured fitting iteration limit apply consistently
  to local and restart models without changing the restart-design rule.
- Alias the renamed `MCAcquisitionObjective` annotation.
- Use `IndexSampler(sample_shape=torch.Size([1]))` for the deterministic sampled
  model inside qEHVI. Modern BoTorch returns an `EnsemblePosterior` for this model.
  The single deterministic sample is the same previously drawn Thompson sample;
  the joint Gaussian-process posterior draws and acquisition rule are unchanged.
- Load the optional legacy `get_gp_samples` helper only if `use_simple_rff=True`.
  Modern BoTorch removed that helper, so this option raises an explicit error.
  The supported/default `use_simple_rff=False` path uses joint posterior sampling.
- Remove unconditional fitting/GPU-memory messages and respect the existing
  `verbose` flag for candidate-generation and success messages.
- Suppress only BoTorch's generic qEHVI numerics warning at construction of the
  deterministic single-sample acquisition. This preserves the authors' exact HVI
  candidate ranking instead of substituting a different acquisition function.

Verified with Python 3.14.5, PyTorch 2.13.0, BoTorch 0.18.1, GPyTorch 1.15.2,
and linear_operator 0.6.1 using a small synthetic two-objective problem: trust-region
initialization, two candidate selections/updates, and an explicit hypervolume
scalarization restart followed by candidate selection. No WLAN training or scenario
generation is part of this compatibility check.

The project wrapper is responsible for objective signs, sequence encoding,
evaluation budgets, a fixed reporting reference point, and notebook progress bars.

## Optional finite scalarization grid

Experiment 6 may register `discrete_hv_weights` on `TRBOState`. Restart designs then
sample from the paper's finite positive-direction grid. Without that optional buffer,
the original hypersphere sampler is used. Candidate selection and GP fitting are unchanged.
