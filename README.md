ARBODHAM: Standard Operating Protocols (SOP)
Protocol 1: Environment & Dependency InitializationThis protocol ensures the computational workspace is configured for high-dimensional transcriptomic processing.
System Requirements: Python 3.9+ environment with at least 8GB RAM to handle large-scale interaction networks.
Library Installation: Execute pip install streamlit pandas numpy requests pyvis.
Visual Engine: Install the Graphviz system binary (v12.0+) and verify dot is accessible via the system PATH to enable ortho-edge rendering.
Protocol 2: Multi-Omic Data Ingestion & NormalizationThis protocol transforms raw genomic signals into a standardized format for cross-cancer comparison.
Input Architecture: Load the Master Node Dataset (expression metrics) and the Tissue-Specific Edge List (interactome weights).
Normalization Logic: Apply Min-Max Scaling to raw scores to bounded ranges [0, 1], incorporating a numerical constant ($\epsilon$) to prevent division-by-zero errors during batch processing.Biotype Categorization: Assign unique identifiers to each molecular entity (mRNA vs. lncRNA/miRNA) to facilitate downstream rule-based routing.
Protocol 3: The Triple Metric Scoring (TMS) PipelineThe core algorithmic protocol for identifying master regulatory drivers.
Step 1 (Magnitude): Calculate the normalized expression intensity for the specific cancer histotype.
Step 2 (Reliability): Integrate statistical confidence intervals to filter out stochastic transcriptomic noise.
Step 3 (Topology): Perform network centrality analysis to measure the node's functional influence over its biological neighbors.
Integration: Fuse these three vectors into the composite Triple Metric Score (TMS).
Protocol 4: Deterministic Clinical TranslationThis protocol maps computational outputs to real-world therapeutic strategies without relying on "black-box" probabilistic models.
Threshold Selection ($\theta$): Apply predefined quantitative hurdles; targets exceeding $\theta$ are fast-tracked for prioritization.
Therapeutic Routing:Protein-Coding: Automatically route to PROTACs or Small-Molecule inhibitors.
Non-Coding (Dark Matter): Route to Antisense Oligonucleotides (ASOs) or RNAi, bypassing traditional "druggability" constraints.
Sentinel Classification: Assign targets to Diagnostic, Prognostic, or Predictive categories based on biomarker confidence scores.
Protocol 5: Pan-Cancer Meta-Analysis & System StabilityEnsuring the framework scales across diverse oncology datasets.
Stability Check: Execute a pre-render validation on all network nodes to prevent memory overflow during high-density visualization.
Universal Driver Identification: Scan the global database to identify "Master Regulators" that satisfy priority criteria across a plurality of cancer types.

## Analysis code for the Cancer Research manuscript (v1.1.0)
The `analysis/` folder contains every script used in the manuscript. Install its requirements with
`pip install -r analysis/requirements.txt` and set the ARB_BASE environment variable to your project folder.

1. `python analysis/arbodham_rebuild.py` - expression processing, networks, TMS, top 2% and multi-cancer hubs
2. `python analysis/validate_arbodham.py` - driver and DepMap benchmarks, permutation null
3. `python analysis/ARBODHAM_cross_validation.py` - leave-one-cancer-out weights, efficacy vs toxicity (Fig. 3A, 4B)
4. `python analysis/purity_cnv.py` - proliferation, purity, 8q24 copy number
5. `python analysis/survival_cox.py` and `python analysis/survival_control_v2.py` - survival meta-analysis and matched controls
6. `python analysis/robustness.py`, `analysis/subsite_check.py`, `analysis/geo_validation.py` - robustness and GEO validation
7. `python analysis/make_figures.py` and `python analysis/make_figures_extra.py` - figures and Supplementary_Tables.xlsx

Input data are public and not included: UCSC Toil TCGA/GTEx (UCSC Xena), GENCODE v23, TCGA Pan-Cancer Clinical Data Resource,
PanCanAtlas ABSOLUTE purity and GISTIC2 calls, DepMap 24Q4 (CRISPRGeneEffect.csv, Model.csv; https://depmap.org/portal/data_page),
OncoKB cancer gene list and GEO GSE42568, GSE15852, GSE31210. Place downloaded files in `external/`.
