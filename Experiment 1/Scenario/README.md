Scenario cache for Experiment 1

The notebook saves complete scenario dictionaries as YYYY-MM-DD_HH-MM-SS_microseconds.pkl.
It checks the newest timestamped file against the current JSON generation settings
and seed, including simulation_time_horizon. The training scenario ends at the
JSON duration. Evaluation uses a separate random fixed-membership target-class
network, so no continuation is added to the cached training scenario. Compatible
fixed-duration scenarios are loaded; otherwise a new one is generated and saved.
After a successful atomic save, older scenario files are deleted regardless of
their settings or seed. Only the latest complete object remains. Reward beta does not invalidate the physical scenario;
its current JSON value is applied to the loaded in-memory copy. SR upload frequency
does invalidate the cache because it changes saved aggregation-round diagnostics.
Class entries and SR rounds are observations only, not stopping criteria. Old
occurrence-limited scenarios are incompatible with this duration-based cache.
