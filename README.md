# 🌐 SixGman: Optical Network Planning and Simulation Toolkit

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24826661.svg)](https://doi.org/10.5281/zenodo.24826661)

SixGman is a **Python-based toolkit** for **optical network modeling, planning, and analysis**.  
It is designed for **researchers, telecom engineers, and students** working in **optical communication networks**.

With SixGman, you can:
- 🏗 **Model optical networks** with nodes, links, and multiple wavelength bands.  
- 📊 **Analyze optical performance** with configurable physical parameters.  
- 📡 **Plan traffic routing & capacity allocation** for large-scale networks.  
- 🎨 **Visualize simulation results** to support network design and optimization.  

---

## ✨ Features

- **Network Modeling** – Define nodes, links, and real/synthetic topologies.  
- **Optical Band Management** – Handle C-band, L-band, or custom bands.  
- **Planning & Simulation**  
  - Compute SNR/OSNR and required margins.  
  - Simulate traffic routing & wavelength assignment (RWA).  
  - Evaluate network KPIs for multi-band scenarios.  
- **Visualization Tools** for network and performance metrics.  
- **Ready for Research & Teaching** – Easy to extend and integrate into experiments.

## 📂 Project Structure


```text
SixGman/
├── src/sixgman/core      # Core classes: Network, Band, PlanningTool
├── src/sixgman/utils     # Utility functions and path handling
├── tests/                # Unit tests for each module
├── examples/             # Jupyter notebooks for simulation examples
├── data/                 # Example data files (.mat, .npz)
├── docs/                 # documentation files
├── results/              # Generated results and network KPIs
```
## 📖 Documentation

Full project documentation is available at:  
👉 [https://sixgman.readthedocs.io/en/latest/](https://sixgman.readthedocs.io/en/latest/)

It includes:
- Installation guide
- Quick start tutorials
- API reference
- Examples and advanced usage

## 🚀 Installation

1️⃣ Direct GitHub Installation (Non-editable)

  - Option 1: Using Python venv (Recommended for lightweight setup)  
  
    ```bash
    # Create virtual environment
    python -m venv .venv
    
    # Activate it
    source .venv/bin/activate    # Linux/Mac
    .venv\Scripts\activate       # Windows
    
    # Install the package
    pip install git+https://github.com/OS-ONDT/SixGman.git
    ```
- Option 2: Using Conda (Recommended for data science users)  

  ```bash
  # Create a conda environment with Python 3.9+
  conda create -n sixgman-env python=3.9 -y
  
  # Activate environment
  conda activate sixgman-env
  
  # Install the package
  pip install git+https://github.com/OS-ONDT/SixGman.git
  ```
2️⃣ Editable Install (Development Mode)

  Clone the repository:
  
  ```bash
  git clone https://github.com/OS-ONDT/SixGman.git
  cd sixgman
  ```

- Option 1: Using Python venv (Recommended for lightweight setup)

  ```bash
  # Create virtual environment
  python -m venv .venv
  
  # Activate it
  source .venv/bin/activate    # Linux/Mac
  .venv\Scripts\activate       # Windows
  
  # Install in editable mode
  pip install -e .
  ```
- Option 2: Using Conda (Recommended for data science users)  

  ```bash
  # Create a conda environment with Python 3.9+
  conda create -n sixgman-env python=3.9 -y
  
  # Activate environment
  conda activate sixgman-env
  
  # Install in editable mode
  pip install -e .
  ```


## ⚡ Quick Start

The `examples/` folder contains one notebook per scenario, topology and traffic growth rate:

```text
examples/
├── MAN157/CAGR_0.x/      # 157-node metro network, CAGR 0.2 ... 0.6
│   ├── MAN157_FullHierarchical_400G.ipynb   # HL4 → HL3 → HL2 → HL1
│   ├── Man157_HL3bypassed_400G.ipynb        # HL3 optically bypassed
│   └── *_1000G.ipynb                        # 1 Tb/s BVTs (CAGR 0.4)
├── TEFNET24/CAGR_0.x/    # 700-node national network, both scenarios
├── journal_plots.ipynb   # figures of the paper
└── reproduce_MAN157.py   # complete run from scratch, with timing
```

Open a notebook from its own folder, for example:

```bash
cd examples/MAN157/CAGR_0.4
jupyter notebook MAN157_FullHierarchical_400G.ipynb
```

Each notebook writes its results to `results/<topology>_<BVT>_CAGR_<x>/<scenario>/` and reuses
cached files (candidate paths, link GSNR, traffic) found there.

## 🔁 Reproducing the paper results

To run the MAN157 test cases from scratch, without any cached files, and print the run time
of each stage:

```bash
python examples/reproduce_MAN157.py full     # full-hierarchical architecture
python examples/reproduce_MAN157.py bypass   # HL3-bypassed architecture
```

Each run takes about 2 minutes on one CPU core and writes its output to
`results/reproduce_MAN157/<scenario>/`. The post-processing (cost, energy, latency and figures)
is in the notebooks and in `sixgman.core.post_process.analyse_result`.

## 🧪 Running Tests
Unit and physical-layer tests are located in the `tests/` folder.
Run all tests (about 5 s) using:

```bash
pip install -e ".[test]"
pytest -v
```
## 📑 Citing SixGman

If you use SixGman in your research, please cite the archived software release:

> M. Rafiei Forooshani and F. Arpanaei, *SixGman: an open-source Python toolkit for physical-layer-aware,
> multi-band planning of hierarchical metro optical networks*, version 0.1.2, Zenodo, 2026.
> https://doi.org/10.5281/zenodo.24826661

```bibtex
@software{sixgman_0_1_2,
  author    = {Rafiei Forooshani, Matin and Arpanaei, Farhad},
  title     = {{SixGman}: an open-source {Python} toolkit for physical-layer-aware, multi-band planning of hierarchical metro optical networks},
  version   = {0.1.2},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.24826661},
  url       = {https://doi.org/10.5281/zenodo.24826661}
}
```

## 📜 License
This project is licensed under the MIT License – see the [LICENSE](LICENSE) file for details.

## 🤝 Contributing

We welcome contributions!  
Please read the [CONTRIBUTING.md](CONTRIBUTING.md) for details.

## 📧 Contact
Maintainers: Matin Rafiei Forooshani, Farhad Arpanaei  
Email: - matinrafiei007@gmail.com, - farhad.arpanaei@OS.es
