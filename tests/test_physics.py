"""Physical-layer checks on the MAN157 metro-core (HL2) links, C+Super-C+L bands."""
import sys
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent
sys.path.append(str(project_root / "src"))

import numpy as np
import pytest
from sixgman.core.network import Network
from sixgman.core.band import Band, OpticalParameters


def test_modulation_thresholds():
    # BER 1e-2 thresholds for 64QAM, 32QAM, 16QAM, 8QAM, QPSK, BPSK [dB]
    expected = [19.74, 16.85, 13.90, 11.40, 7.33, 4.32]
    np.testing.assert_allclose(OpticalParameters().target_SNR_dB, expected, atol=0.01)


def test_channel_bandwidth():
    p = OpticalParameters(Rs_mat=64e9, rof=0.1)
    assert p.B_ch == pytest.approx(70.4e9)


@pytest.fixture(scope="module")
def hl2_gsnr(tmp_path_factory):
    net = Network(topology_name="MAN157")
    net.load_topology(filepath=str(project_root / "data/MAN157Nodes.mat"), matrixName="MAN157Nodes")
    net.define_hierarchy(HL1_standalone=[1, 5], HL2_standalone=[0, 2, 3, 4],
                         HL3_standalone=list(range(6, 39)), HL4_standalone=list(range(39, 157)))
    par = OpticalParameters(Rs_mat=64e9)
    c = Band("C", 190.65, 196.675, par, net, channel_spacing=0.075)
    l = Band("L", 184.525, 190.565, par, net, channel_spacing=0.075)
    spec_c = c.calc_spectrum()
    spec = np.concatenate((spec_c, l.calc_spectrum()))
    pch = np.arange(-6, -0.9, 0.1)
    gsnr, thr, thr_opt, p_opt = c.process_link_gsnr(
        f_c_axis=spec * 1e12, Pch_dBm=pch, num_Ch_mat=np.arange(1, len(spec) - 1),
        spectrum_C=spec_c, Nspan_array=np.ones(len(net.all_links), dtype=int),
        hierarchy_level=2, minimum_hierarchy_level=4,
        result_directory=tmp_path_factory.mktemp("gsnr"))
    f = spec[:gsnr.shape[1]]
    return gsnr, thr, p_opt, pch, f


def test_gsnr_range(hl2_gsnr):
    gsnr, _, _, _, _ = hl2_gsnr
    assert np.all(np.isfinite(gsnr))
    # metro links of a few to tens of km: GSNR above PM-64QAM threshold and below 45 dB
    assert gsnr.min() > OpticalParameters().target_SNR_dB[0]
    assert gsnr.max() < 45


def test_isrs_tilt(hl2_gsnr):
    # ISRS moves power to low frequencies: within the C band, the highest-frequency
    # channels have lower GSNR than the lowest-frequency ones on every link
    gsnr, _, _, _, f = hl2_gsnr
    c_band = f > 190.6
    hi = gsnr[:, c_band][:, np.argsort(f[c_band])[-5:]].mean(axis=1)
    lo = gsnr[:, c_band][:, np.argsort(f[c_band])[:5]].mean(axis=1)
    assert np.all(lo > hi)


def test_optimum_launch_power(hl2_gsnr):
    _, thr, p_opt, pch, _ = hl2_gsnr
    for k in range(thr.shape[0]):
        assert p_opt[k] == pytest.approx(pch[np.argmax(thr[k])])
