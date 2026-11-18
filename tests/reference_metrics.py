"""Historical load-sharing formula, with the agreed link indexing correction."""
import numpy as np

def evaluate_mean_throughput(env):
    """
    Evaluate the mean throughput of the network in Mbps.

    Args:
        env: Environment object with aps, stas, connection_matrix, and _get_state method.

    Returns:
        float: Mean throughput across all STAs in Mbps.
    """
    # Get state: [SINRs, data_rates, loads]
    state = env._get_state()
    num_stas = env.num_stas
    num_aps = env.num_aps

    # Extract SINRs (first num_stas * num_aps elements)
    sinrs = state[:num_stas * num_aps].reshape(num_aps, num_stas).T  # (num_stas, num_aps)

    # Get bandwidth from first AP (assume all APs have same bandwidth)
    bandwidth = env.aps[0].bandwidth  # in MHz

    # Compute data rates using Shannon capacity: bandwidth * log2(1 + 10^(SNR/10))
    data_rates = bandwidth * np.log2(1 + 10 ** (sinrs / 10))  # (num_stas, num_aps), in Mbps

    # Compute throughput for each STA
    throughputs = np.zeros(num_stas)
    for i in range(num_stas):
        for j in range(num_aps):
            if env.connection_matrix[i, j] == 1:
                # Count number of STAs connected to AP j
                num_stas_on_ap = np.sum(env.connection_matrix[:, j])
                if num_stas_on_ap > 0:
                    throughputs[i] = data_rates[i, j] / num_stas_on_ap
                break  # STA connected to at most one AP

    # Compute mean throughput
    mean_throughput = np.mean(throughputs)

    return mean_throughput
