"""Short native calibration sweep; no scenario generator or learning is invoked.

Run from the project root: python -m ns3_backend.radio_check
One AP and one STA isolate path loss and receiver noise from interference.
"""
import csv
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from cluster_environment import Cluster_Environment
from python_radio import configure_python_radio
from .client import check_runtime
from .smoke_check import Worker


def run_check(params, distances=(0., .5, 1., 5., 10., 25., 50.)):
    runtime = check_runtime(params)
    config, ap_params = params['ns3'], params['ap_base_params']
    rows = []
    for channel, frequency in params['channel_freqs'].items():
        ap = SimpleNamespace(position=np.zeros(2), central_freq=frequency, **ap_params)
        sta = SimpleNamespace(get_position=lambda t: np.array([t, 0.]))
        legacy = Cluster_Environment([sta], [ap])
        matched = deepcopy(legacy)
        aligned_params = dict(params, python_radio_model='ns3_matched')
        configure_python_radio(matched.aps, aligned_params)
        records = [
            'CONFIG 1 43 {} {} {} {} {} {} {} {} {} {}'.format(
                ap.bandwidth, config['cca_sensitivity_dbm'], config['cca_ed_dbm'],
                config['noise_figure_db'], config['packet_size_bytes'],
                config['downlink_fraction'], config['path_loss_exponent'],
                config['reference_loss_db'], config['measurement_max_age_s'], config['mcs']),
            f'AP 0 {channel} {ap.tx_power} 0 0',
            f'STA 0 {params["sta_base_params"].get("max_tx_power",20)} {distances[0]} 0',
            'EVENT 0 ACTIVE AP 0 1', 'EVENT 0 ACTIVE STA 0 1', 'EVENT 0 RATE 0 10',
        ]
        records.extend(f'EVENT {i*500_000_000} MOVE 0 {d} 0' for i,d in enumerate(distances))
        worker = Worker(config['command'], config.get('timeout_s', 120))
        try:
            worker.exchange('\n'.join([*records, 'END', '']))
            worker.exchange('SET 1 0 0\n')
            for i, distance in enumerate(distances):
                snapshot = worker.exchange(f'ADVANCE {i*500_000_000+450_000_000}\n')
                link = snapshot['links'][0]
                if not link['measured'] or snapshot['actual_ap_ids'] != [0]:
                    raise RuntimeError(f'No fresh associated packet sample at {distance} m, channel {channel}')
                original = float(legacy._get_link_sinrs_db(distance)[0, 0])
                aligned = float(matched._get_link_sinrs_db(distance)[0, 0])
                rows.append(dict(channel=int(channel), distance_m=distance,
                    legacy_python_db=original, matched_python_db=aligned,
                    ns3_estimate_db=link['estimate_sinr_db'], ns3_packet_db=link['sinr_db'],
                    legacy_minus_estimate_db=original-link['estimate_sinr_db'],
                    matched_minus_estimate_db=aligned-link['estimate_sinr_db'],
                    matched_minus_packet_db=aligned-link['sinr_db'],
                    packet_sample_time_ns=link['sample_time_ns'], packet_samples=link['sample_count']))
        finally:
            worker.close()
        print(f'Checked channel {channel}: {len(distances)} distances, fresh packet observations.', flush=True)
    return {'runtime': runtime, 'parameters': deepcopy(params), 'rows': rows,
            'max_abs_matched_estimate_error_db': max(abs(r['matched_minus_estimate_db']) for r in rows),
            'max_abs_matched_packet_error_db': max(abs(r['matched_minus_packet_db']) for r in rows),
            'max_abs_nonzero_distance_packet_error_db': max(
                abs(r['matched_minus_packet_db']) for r in rows if r['distance_m'] > 0),
            'scope': 'One AP, one STA, no competing BSS; packet samples may use different bandwidths.',
            'zero_distance_exception': 'ns-3.45 MultiModelSpectrumChannel skips propagation loss '
                'when positions are identical. The worker candidate estimate still uses the '
                'reference loss. Zero-distance rows are retained, but reported separately.'}


if __name__ == '__main__':
    root = Path(__file__).resolve().parents[1]
    params = json.loads((root/'Experiment 1/simulation_parameters.json').read_text(encoding='utf-8'))
    report = run_check(params)
    output = root/'Experiment 1/results/radio_calibration'
    output.mkdir(parents=True, exist_ok=True)
    (output/'comparison.json').write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
    with (output/'comparison.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(report['rows'][0]))
        writer.writeheader(); writer.writerows(report['rows'])
    print(json.dumps({key:value for key,value in report.items() if key not in ('rows','parameters')}, indent=2))
    print('Saved:', output)
