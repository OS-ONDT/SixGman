"""Reproduce the MAN157 test cases of the SixGman paper from scratch.

Runs the complete planning workflow (candidate paths, link GSNR, 10-year planning)
for the full-hierarchical or the HL3-bypassed architecture (CAGR 40 %, 400G BVTs),
without using any cached results, and reports the wall-clock time of each stage.

Usage (from the repository root):
    python examples/reproduce_MAN157.py full
    python examples/reproduce_MAN157.py bypass
Results are written to results/reproduce_MAN157/<scenario>/.
"""
import sys, os, time, json, warnings
from pathlib import Path
try:
    import resource
except ImportError:  # Windows
    resource = None
repo = Path(__file__).resolve().parents[1]
scenario = sys.argv[1] if len(sys.argv) > 1 else 'full'
assert scenario in ('full', 'bypass'), "scenario must be 'full' or 'bypass'"
results_dir = repo / 'results' / 'reproduce_MAN157' / scenario
results_dir.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(repo / "src"))
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import io, contextlib
from sixgman.core.network import Network
from sixgman.core.band import Band, OpticalParameters
from sixgman.core.planning import PlanningTool

T = {}
def tic(): return time.perf_counter()
quiet = contextlib.redirect_stdout(io.StringIO())

t0 = tic()
network = Network(topology_name='MAN157')
network.load_topology(filepath=str(repo / 'data/MAN157Nodes.mat'), matrixName='MAN157Nodes')
if scenario == 'full':
    hl_dict = network.define_hierarchy(HL1_standalone=[1, 5], HL2_standalone=[0, 2, 3, 4],
                                       HL3_standalone=list(range(6, 39)), HL4_standalone=list(range(39, 157)))
else:  # HL3 nodes become HL4 sources; HL3 links merge into the HL4 sub-network
    hl_dict = network.define_hierarchy(HL1_standalone=[1, 5], HL2_standalone=[0, 2, 3, 4],
                                       HL4_standalone=list(range(6, 39)) + list(range(39, 157)),
                                       HL4_colocated=[0, 2, 3, 4] + [1, 5])
HL4_Standalone = hl_dict['HL4']['standalone']; HL4_colocated = hl_dict['HL4']['colocated']
HL3_Standalone = hl_dict.get('HL3', {}).get('standalone', []); HL3_colocated = hl_dict.get('HL3', {}).get('colocated', [])
HL2_Standalone = hl_dict['HL2']['standalone']; HL2_colocated = hl_dict['HL2']['colocated']
HL1_Standalone = hl_dict['HL1']['standalone']
arr = np.arange(network.adjacency_matrix.shape[0])
Optical_Nodes = arr[~np.isin(arr, HL2_Standalone + HL3_Standalone + HL4_Standalone + HL1_Standalone)]

c_band_params = OpticalParameters(Rs_mat=64e9)
c_band = Band(name='C', start_freq=190.65, end_freq=196.675, opt_params=c_band_params,
              network_instance=network, channel_spacing=0.075)
l_band = Band(name='L', start_freq=184.525, end_freq=190.565, opt_params=OpticalParameters(Rs_mat=64e9),
              network_instance=network, channel_spacing=0.075)
spectrum_C = c_band.calc_spectrum(); spectrum = np.concatenate((spectrum_C, l_band.calc_spectrum()))
f_c_axis = spectrum * 1e12
Pch_dBm = np.arange(-6, -0.9, 0.1)
num_Ch_mat = np.arange(1, len(spectrum) - 1)
num_fslots = len(num_Ch_mat)
C_n, SC_n = int(4800 / 75), int(1200 / 75)
planner = PlanningTool(network_instance=network, bands=[c_band, l_band], optical_parameters=c_band_params,
                       grid_center=f_c_axis, period_time=10)
all_node_degree = network.get_node_degrees(np.arange(network.adjacency_matrix.shape[0]))[:, 1]
T['setup'] = tic() - t0

minimum_hierarchy_level = 4
levels = [4, 3, 2] if scenario == 'full' else [4, 2]
T['kpaths'] = T['gsnr'] = T['plan'] = 0.0
for hierarchy_level in levels:
    if scenario == 'full':
        cfg = {2: (HL2_Standalone, HL2_colocated, HL4_Standalone + HL3_Standalone, 0, 3),
               3: (HL3_Standalone, HL3_colocated, HL4_Standalone, 1, 4),
               4: (HL4_Standalone, HL4_colocated, [], 2, None)}
    else:
        cfg = {2: (HL2_Standalone, HL2_colocated, HL4_Standalone, 1, 4),
               4: (HL4_Standalone, HL4_colocated, [], 2, None)}
    HL_Standalone, HL_colocated, HL_lower, cap_idx, prev_level = cfg[hierarchy_level]
    HL_all = np.concatenate((HL_Standalone, HL_colocated))
    _, subnetMatrix_HL = network.compute_hierarchy_subgraph(hierarchy_level, minimum_hierarchy_level)
    HL_connected_nodes = network.get_neighbor_nodes(HL_Standalone) - set(HL_lower)

    t = tic()
    with quiet:
        k_paths = 100; source_not_found = list(HL_Standalone)
        while len(source_not_found) != 0:
            KP = []
            for src in HL_Standalone:
                for dest in HL_connected_nodes:
                    KP = network.compute_k_shortest_paths(subnetMatrix_HL, KP, source=src, target=dest, k=k_paths)
            K_df = pd.DataFrame(KP)
            K_df_sorted = K_df.sort_values(['src_node', 'num_hops', 'distance'], kind='stable')
            pairs_disjoint = network.land_pair_finder(HL_Standalone, K_df_sorted, num_pairs=1)
            source_not_found = np.setdiff1d(HL_Standalone, pairs_disjoint['src_node'].unique())
            k_paths += 20
        KPC = []
        for src in HL_colocated:
            for dest in HL_connected_nodes:
                if src != dest:
                    KPC = network.compute_k_shortest_paths(subnetMatrix_HL, KPC, source=src, target=dest, k=(20 if scenario == 'full' else 1))
        KC_df = pd.DataFrame(KPC)
        KC_sorted = KC_df.sort_values(['src_node', 'dest_node', 'num_hops', 'distance'], kind='stable')
    T['kpaths'] += tic() - t

    t = tic()
    with quiet:
        GSNR_opt_link, _, _, power_opt_link = c_band.process_link_gsnr(
            f_c_axis=f_c_axis, Pch_dBm=Pch_dBm, num_Ch_mat=num_Ch_mat, spectrum_C=spectrum_C,
            Nspan_array=np.ones(network.all_links.shape[0], dtype=int), hierarchy_level=hierarchy_level,
            minimum_hierarchy_level=minimum_hierarchy_level, result_directory=results_dir)
    T['gsnr'] += tic() - t

    t = tic()
    with quiet:
        planner.initialize_planner(num_fslots=num_fslots, hierarchy_level=hierarchy_level,
                                   minimum_hierarchy_level=minimum_hierarchy_level, SR=64e9,
                                   Max_bit_rate_BVT=np.array([400, 320, 260, 200, 120, 64]),
                                   Ref_license_capacity=np.array([100, 80, 65, 50, 30, 16]), FP_max_num=20,
                                   band_sepration_idx=[C_n, C_n + SC_n])
        if hierarchy_level == minimum_hierarchy_level:
            planner.generate_initial_traffic_profile(num_nodes=len(HL_all), optical_nodes=Optical_Nodes,
                                                     monteCarlo_steps=100, min_rate=20, max_rate=200, seed=50,
                                                     result_directory=results_dir)
            planner.simulate_traffic_annual(lowest_hierarchy_dict=hl_dict['HL4'], CAGR=0.4, result_directory=results_dir)
        planner.run_planner(hierarchy_level=hierarchy_level, prev_hierarchy_level=prev_level,
                            pairs_disjoint=pairs_disjoint, kpair_standalone=1, kpair_colocated=1,
                            candidate_paths_standalone_df=K_df, candidate_paths_colocated_df=KC_sorted,
                            P_opt_links=power_opt_link, GSNR_opt_link=GSNR_opt_link,
                            Nspan_array=np.ones(len(network.all_links)), all_node_degree=all_node_degree,
                            minimum_level=minimum_hierarchy_level, node_cap_update_idx=cap_idx,
                            result_directory=results_dir)
    T['plan'] += tic() - t
    print(f'HL{hierarchy_level} done', {k: round(v, 1) for k, v in T.items()}, flush=True)

T['total'] = sum(T.values())
if resource is not None:
    T['peak_rss_MB'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
print('TIMING', json.dumps({k: round(v, 1) for k, v in T.items()}))
json.dump(T, open(results_dir / 'timing.json', 'w'), indent=1)
