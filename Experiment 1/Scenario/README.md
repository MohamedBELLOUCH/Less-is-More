Scenario cache for Experiment 1

The notebook saves complete scenario dictionaries as YYYY-MM-DD_HH-MM-SS_microseconds.pkl.
It checks the newest timestamped file against the current JSON generation settings
and seed. Compatible scenarios are loaded; otherwise a new one is generated and saved.
Older files are retained. Reward beta does not invalidate the physical scenario;
its current JSON value is applied to the loaded in-memory copy. SR upload frequency
does invalidate the cache: SR horizons count scheduled aggregation rounds every Q
completed slots, including empty rounds. Caches using AP-slot counts are incompatible.
