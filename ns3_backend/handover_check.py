"""Native queue/handover regression: two APs, two STAs, no training or paper outputs."""
import argparse
import json
from pathlib import Path

from .smoke_check import Worker, _require


def run_handover_check(command, *, channels=(38, 46), seed=1042, timeout=120):
    """Saturate queues and switch BSS sixteen times, including returning to old peers.

    Before the queue cleanup, the default case aborts on the first channel change
    at 0.251346382 s with missing EHT capabilities for the previous AP.
    """
    worker = Worker(command, timeout)
    records = [f'CONFIG 1 {seed} 40 -62 -62 7 1200 0.5 2 46.75 0.1 4',
        f'AP 0 {channels[0]} 20 0 0', f'AP 1 {channels[1]} 20 5 0',
        'STA 0 20 1 0', 'STA 1 20 4 0',
        'EVENT 0 ACTIVE AP 0 1', 'EVENT 0 ACTIVE AP 1 1',
        'EVENT 0 ACTIVE STA 0 1', 'EVENT 0 ACTIVE STA 1 1',
        'EVENT 0 RATE 0 100', 'EVENT 0 RATE 1 100', 'END', '']
    snapshots = []
    try:
        worker.exchange('\n'.join(records))
        for index in range(16):
            owner = index % 2
            _require(worker.exchange(f'SET 2 0 {owner} 1 {1-owner}\n').get('ok'), 'Handover rejected')
            stamp = (index+1)*200_000_000
            state = worker.exchange(f'ADVANCE {stamp}\n')
            _require(state['time_ns'] == stamp, 'Handover advanced the wrong clock')
            _require(all(actual in (-1, wanted) for actual, wanted in
                         zip(state['actual_ap_ids'], (owner, 1-owner))), 'STA retained an obsolete BSS')
            _require(all(0 <= delivered <= offered for delivered, offered in
                         zip(state['delivered_bytes'], state['offered_bytes'])), 'Invalid packet accounting')
            snapshots.append(state)
        _require(all(value > 0 for value in snapshots[-1]['tx_delivered_bytes']),
                 'Expected native delivery from both APs and both STAs')
        _require(all(last > first for first, last in zip(snapshots[0]['delivered_bytes'],
                                                       snapshots[-1]['delivered_bytes'])),
                 'Delivery stopped after handovers')
        return {'channels': channels, 'seed': seed, 'handovers_per_sta': 15,
                'duration_s': 3.2, 'delivered_bytes': snapshots[-1]['delivered_bytes'],
                'transmitter_delivered_bytes': snapshots[-1]['tx_delivered_bytes']}
    finally:
        worker.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parameters', type=Path,
                        default=Path(__file__).resolve().parents[1]/'Experiment 2/simulation_parameters.json')
    args = parser.parse_args()
    params = json.loads(args.parameters.read_text(encoding='utf-8'))
    from .client import check_runtime
    check_runtime(params)
    for channels in ((38,46), (38,38)):
        print(json.dumps(run_handover_check(params['ns3']['command'], channels=channels)), flush=True)
