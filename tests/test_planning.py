import sys
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent
sys.path.append(str(project_root / "src"))

import numpy as np
from sixgman.core.planning import PlanningTool
from sixgman.core.network import Network
from sixgman.core.band import Band, OpticalParameters


def test_planning_initialization():
    network = Network(topology_name="MAN157")
    params = OpticalParameters()
    bands = [Band(name='C', start_freq=190.65, end_freq=196.675, opt_params=params,
                  network_instance=network, channel_spacing=0.05)]
    grid = bands[0].calc_spectrum() * 1e12
    planning = PlanningTool(network_instance=network, bands=bands,
                            optical_parameters=params, grid_center=grid, period_time=10)
    assert isinstance(planning, PlanningTool)
    assert planning.period_time == 10
