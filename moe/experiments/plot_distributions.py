import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

def main():
    # Locate results/distribution_sweep.csv relative to project root or experiments folder
    csv_path = 'results/distribution_sweep.csv'
    if not os.path.exists(csv_path):
        csv_path = os.path.join('..', 'results', 'distribution_sweep.csv')
    
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Could not find distribution_sweep.csv at {csv_path}")

    df = pd.read_csv(csv_path)
    
    # Set plot style
    sns.set_theme(style="whitegrid")
    plt.figure(figsize=(10, 6))
    
    # Convert latency to milliseconds for clarity
    df['latency_per_token_ms'] = df['latency_per_token_ns'] / 1e6
    
    # Plot Latency vs HBM capacity for balanced, moderate, and skewed distributions
    sns.lineplot(
        data=df,
        x='hbm_capacity_experts',
        y='latency_per_token_ns',
        hue='distribution',
        marker='o',
        linewidth=2.5
    )
    
    plt.title('Modeled Expert Access Latency vs HBM Capacity', fontsize=14, fontweight='bold', pad=15)
    plt.xlabel('HBM Capacity (Number of Experts)', fontsize=12, labelpad=10)
    plt.ylabel('Latency per Token (ns)', fontsize=12, labelpad=10)
    plt.legend(title='Workload Distribution', title_fontsize='11', fontsize='10')
    plt.tight_layout()
    
    # Save output plot to the root plots directory
    os.makedirs('plots', exist_ok=True)
    output_path = os.path.join('plots', 'latency_vs_hbm_distribution.png')
    plt.savefig(output_path, dpi=300)
    print(f"Plot saved successfully to {output_path}")
    plt.close()

if __name__ == '__main__':
    main()