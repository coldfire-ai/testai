
import os
import pandas as pd
import numpy as np
from pydeseq2.dds import DeseqDataSet
from pydeseq2.ds import DeseqStats
from langchain.tools import tool
import scanpy as sc

# Helper to ensure directory exists
DATA_DIR = "data_temp"
os.makedirs(DATA_DIR, exist_ok=True)

@tool
def load_or_generate_data(file_path: str = None, n_samples: int = 20, n_genes: int = 100):
    """
    Loads single-cell RNA-seq data from a file (CSV or h5ad) or generates synthetic data if no path is provided.
    
    Args:
        file_path (str, optional): Path to the data file, or "pbmc3k" to use the famous dataset. Defaults to None.
        n_samples (int, optional): Number of samples to generate if file_path is None. Defaults to 20.
        n_genes (int, optional): Number of genes to generate if file_path is None. Defaults to 100.
        
    Returns:
        str: A JSON string containing paths to the saved 'counts.csv' and 'metadata.csv' files, which can be used in subsequent steps.
    """
    if file_path == "pbmc3k":
        # Load the famous PBMC 3k dataset from 10x Genomics via Scanpy
        # This dataset contains ~2700 cells and ~32,000 genes.
        print("Loading PBMC 3k dataset via Scanpy...")
        adata = sc.datasets.pbmc3k()
        
        # Filter cells and genes for a quicker demo analysis
        # Keep top 500 cells and 200 highly variable genes for speed in this demo
        sc.pp.filter_cells(adata, min_genes=200)
        sc.pp.filter_genes(adata, min_cells=3)
        
        # Subsample for speed
        if n_samples < adata.n_obs:
            sc.pp.subsample(adata, n_obs=n_samples)
            
        # Select highly variable genes to reduce feature space for DEA demo
        sc.pp.highly_variable_genes(adata, n_top_genes=n_genes)
        adata = adata[:, adata.var['highly_variable']]
        
        counts = pd.DataFrame(adata.X.toarray() if hasattr(adata.X, 'toarray') else adata.X, 
                              index=adata.obs_names, columns=adata.var_names)
        
        # Simulate a condition for DEA testing since PBMC3k doesn't have a treatment
        # Let's split arbitrarily or by a simple clustering (but let's keep it simple: random split)
        # In a real scenario, you'd have actual conditions.
        conditions = ['Control'] * (len(counts)//2) + ['Treated'] * (len(counts) - len(counts)//2)
        metadata = pd.DataFrame({'condition': conditions}, index=counts.index)
        
    elif file_path and os.path.exists(file_path):
        if file_path.endswith('.h5ad'):
            adata = sc.read_h5ad(file_path)
            counts = pd.DataFrame(adata.X.toarray() if hasattr(adata.X, 'toarray') else adata.X, 
                                  index=adata.obs_names, columns=adata.var_names)
            metadata = adata.obs
        elif file_path.endswith('.csv'):
            counts = pd.read_csv(file_path, index_col=0)
            metadata = pd.DataFrame({'condition': ['A'] * (len(counts)//2) + ['B'] * (len(counts) - len(counts)//2)},
                                    index=counts.index)
        else:
            return "Unsupported file format. Please use .csv or .h5ad."
    else:
        # Generate synthetic data
        print(f"Generating synthetic data with {n_samples} samples and {n_genes} genes...")
        counts = pd.DataFrame(np.random.randint(0, 100, size=(n_samples, n_genes)),
                              index=[f"sample_{i}" for i in range(n_samples)],
                              columns=[f"gene_{i}" for i in range(n_genes)])
        # Add some differential expression
        counts.iloc[:n_samples//2, 0:10] += 50 
        
        metadata = pd.DataFrame({
            'condition': ['Control'] * (n_samples // 2) + ['Treated'] * (n_samples - n_samples // 2),
            'batch': ['Batch1'] * (n_samples // 2) + ['Batch2'] * (n_samples - n_samples // 2)
        }, index=counts.index)

    counts_path = os.path.join(DATA_DIR, "counts.csv")
    metadata_path = os.path.join(DATA_DIR, "metadata.csv")
    
    counts.to_csv(counts_path)
    metadata.to_csv(metadata_path)
    
    return f"Data loaded/generated. Counts saved to {counts_path}, Metadata saved to {metadata_path}. Metadata columns: {list(metadata.columns)}"

@tool
def run_differential_expression(counts_file: str, metadata_file: str, design_factors: str, contrast_column: str, contrast_level: str, reference_level: str):
    """
    Runs Differential Expression Analysis using PyDESeq2.
    
    Args:
        counts_file (str): Path to the counts CSV file.
        metadata_file (str): Path to the metadata CSV file.
        design_factors (str): Design formula for the analysis (e.g., "condition", "batch + condition").
        contrast_column (str): The column in metadata to perform contrast on (e.g., "condition").
        contrast_level (str): The level to compare (numerator), e.g., "Treated".
        reference_level (str): The reference level (denominator), e.g., "Control".
        
    Returns:
        str: Path to the results CSV file containing differential expression statistics.
    """
    if not os.path.exists(counts_file) or not os.path.exists(metadata_file):
        return "Error: Input files not found."
        
    counts = pd.read_csv(counts_file, index_col=0)
    metadata = pd.read_csv(metadata_file, index_col=0)
    
    # Ensure design factors are in metadata
    factors = [f.strip() for f in design_factors.split('+')]
    for f in factors:
        if f not in metadata.columns:
            return f"Error: Design factor '{f}' not found in metadata columns: {list(metadata.columns)}"
            
    try:
        dds = DeseqDataSet(
            counts=counts,
            metadata=metadata,
            design_factors=design_factors,
            refit_cooks=True,
            n_cpus=4
        )
        
        dds.deseq2()
        
        stat_res = DeseqStats(
            dds, 
            contrast=[contrast_column, contrast_level, reference_level],
            n_cpus=4
        )
        
        stat_res.summary()
        
        res = stat_res.results_df
        results_path = os.path.join(DATA_DIR, "dea_results.csv")
        res.to_csv(results_path)
        
        # basic filtering for significant genes
        sig_genes = res[(res['padj'] < 0.05) & (abs(res['log2FoldChange']) > 1)]
        
        return f"Analysis complete. Results saved to {results_path}. Found {len(sig_genes)} significant genes (padj < 0.05, |LFC| > 1). Top genes: {sig_genes.index.tolist()[:5]}"
        
    except Exception as e:
        return f"Error during PyDESeq2 analysis: {str(e)}"

