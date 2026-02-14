
import json

notebook_content = {
 "cells": [
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "# Single-Cell Differential Expression Analysis with LangChain & PyDESeq2\n",
    "\n",
    "This notebook demonstrates how to use LangChain agents with PyDESeq2 to perform differential expression analysis on single-cell data. \n",
    "We use `langchain-anthropic` (Claude) as the LLM."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Install necessary packages\n",
    "%pip install pydeseq2 langchain langchain-anthropic pandas numpy matplotlib scanpy"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "import os\n",
    "import pandas as pd\n",
    "import numpy as np\n",
    "import matplotlib.pyplot as plt\n",
    "from langchain_anthropic import ChatAnthropic\n",
    "from langchain.agents import initialize_agent, AgentType\n",
    "from dea_tools import load_or_generate_data, run_differential_expression\n",
    "\n",
    "# Ensure data directory exists\n",
    "os.makedirs(\"data_temp\", exist_ok=True)"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Setup environment variables for Anthropic API Key\n",
    "# os.environ[\"ANTHROPIC_API_KEY\"] = \"sk-your-api-key\""
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Initialize the LLM (Claude)\n",
    "llm = ChatAnthropic(model=\"claude-3-opus-20240229\", temperature=0)\n",
    "\n",
    "# Define tools\n",
    "tools = [load_or_generate_data, run_differential_expression]\n",
    "\n",
    "# Initialize the Agent\n",
    "agent = initialize_agent(\n",
    "    tools,\n",
    "    llm,\n",
    "    agent=AgentType.STRUCTURED_CHAT_ZERO_SHOT_REACT_DESCRIPTION,\n",
    "    verbose=True\n",
    ")"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## Run Analysis Workflow\n",
    "We will ask the agent to generate synthetic data and then run the differential expression analysis."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "query = \"\"\"\n",
    "1. Load the 'pbmc3k' dataset (use file_path='pbmc3k') with a subset of 100 samples and 500 genes for speed.\n",
    "2. Run differential expression analysis on the loaded data. \n",
    "   Compare 'Treated' vs 'Control' using the 'condition' column.\n",
    "   The design factor should be 'condition'.\n",
    "\"\"\"\n",
    "\n",
    "response = agent.run(query)\n",
    "print(response)"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## Visualize Results\n",
    "Let's inspect the output file manually to verify the results."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "results_path = \"data_temp/dea_results.csv\"\n",
    "\n",
    "if os.path.exists(results_path):\n",
    "    df = pd.read_csv(results_path, index_col=0)\n",
    "    print(\"Top 5 significant genes:\")\n",
    "    print(df.sort_values('padj').head())\n",
    "    \n",
    "    # Volcano Plot\n",
    "    plt.figure(figsize=(10, 6))\n",
    "    plt.scatter(df['log2FoldChange'], -np.log10(df['padj']), c=(df['padj'] < 0.05), cmap='viridis', alpha=0.7)\n",
    "    plt.xlabel(\"Log2 Fold Change\")\n",
    "    plt.ylabel(\"-Log10 Adjusted P-value\")\n",
    "    plt.title(\"Volcano Plot: Treated vs Control\")\n",
    "    plt.axhline(-np.log10(0.05), color='r', linestyle='--', label='p-adj = 0.05')\n",
    "    plt.axvline(1, color='b', linestyle='--', label='LFC = 1')\n",
    "    plt.axvline(-1, color='b', linestyle='--')\n",
    "    plt.legend()\n",
    "    plt.show()\n",
    "else:\n",
    "    print(\"Results file not found. Did the agent run successfully?\")"
   ]
  }
 ],
 "metadata": {
  "kernelspec": {
   "display_name": "Python 3",
   "language": "python",
   "name": "python3"
  },
  "language_info": {
   "codemirror_mode": {
    "name": "ipython",
    "version": 3
   },
   "file_extension": ".py",
   "mimetype": "text/x-python",
   "name": "python",
   "nbconvert_exporter": "python",
   "pygments_lexer": "ipython3",
   "version": "3.8.5"
  }
 },
 "nbformat": 4,
 "nbformat_minor": 4
}

with open("pydeseq2_langchain_analysis.ipynb", "w") as f:
    json.dump(notebook_content, f, indent=1)
