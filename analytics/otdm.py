import pandas as pd
import numpy as np
from sklearn.cluster import DBSCAN
import matplotlib.pyplot as plt
from pathlib import Path
import sys
from datetime import datetime, timezone

def run_otdm_analysis(df):
    """
    Orbital Traffic Density Metric (OTDM)

    Calculates:
    - Approximate orbital altitude from mean motion
    - 50 km altitude shells
    - Satellite density by altitude shell and inclination band

    Returns:
    {
        "pivot": Heatmap dataframe,
        "top_cell": Most congested orbital cell
    }
    """

    working_df = df.copy()

    # ==================================================
    # Constants
    # ==================================================

    MU = 398600.4418      # km³/s²
    EARTH_RADIUS = 6378   # km

    # ==================================================
    # Convert Mean Motion to Numeric
    # ==================================================

    working_df["MEAN_MOTION"] = pd.to_numeric(
        working_df["MEAN_MOTION"],
        errors="coerce"
    )

    working_df = working_df.dropna(
        subset=["MEAN_MOTION"]
    )

    # ==================================================
    # Mean Motion → Altitude
    # ==================================================

    n = working_df["MEAN_MOTION"]

    # rev/day → rad/sec
    n_rad = n * (2 * np.pi) / 86400

    # Semi-major axis
    a = (MU / (n_rad ** 2)) ** (1 / 3)

    # Altitude above Earth
    working_df["ALTITUDE"] = a - EARTH_RADIUS

    # ==================================================
    # Remove Invalid Altitudes
    # ==================================================

    working_df = working_df[
        working_df["ALTITUDE"] > 0
    ]

    # ==================================================
    # Create 50 km Altitude Shells
    # ==================================================

    working_df["ALTITUDE_SHELL"] = (
        np.floor(
            working_df["ALTITUDE"] / 50
        ) * 50
    ).astype(int)

    # ==================================================
    # Group by Altitude Shell + Inclination Band
    # ==================================================

    grouped = (
        working_df
        .groupby(
            ["ALTITUDE_SHELL", "INC_BAND"],
            observed=True
        )
        .size()
        .reset_index(name="count")
    )

    grouped = grouped[
        grouped["count"] > 0
    ]

    # ==================================================
    # OTDM %
    # ==================================================

    total_satellites = len(working_df)

    grouped["otdm_pct"] = (
        grouped["count"]
        / total_satellites
    ) * 100

    # ==================================================
    # Heatmap Pivot Table
    # ==================================================

    pivot = (
        grouped.pivot(
            index="ALTITUDE_SHELL",
            columns="INC_BAND",
            values="otdm_pct"
        )
        .fillna(0)
        .sort_index()
    )
    pivot.columns = pivot.columns.astype(str)

    # ==================================================
    # Most Congested Cell
    # ==================================================

    if len(grouped) > 0:

        top_row = grouped.loc[
            grouped["count"].idxmax()
        ]

        top_cell = {
            "altitude_shell": int(
                top_row["ALTITUDE_SHELL"]
            ),
            "inclination_band": str(
                top_row["INC_BAND"]
            ),
            "count": int(
                top_row["count"]
            ),
            "otdm_pct": round(
                float(top_row["otdm_pct"]),
                2
            )
        }

    else:

        top_cell = None

    return {
        "pivot": pivot,
        "top_cell": top_cell
    }


def find_hotspots(positions_df, epsilon=50, min_samples=5):
    """
    DBSCAN spatial clustering for orbital congestion hotspot detection.
    
    Uses 3D ECI coordinates to identify satellite clusters (hotspots) in space.
    Clusters represent regions of high satellite density that may indicate
    collision risk hotspots.
    
    Parameters:
        positions_df (pd.DataFrame): DataFrame with columns x, y, z (ECI km), alt_km
        epsilon (float): DBSCAN epsilon parameter in km (default: 50 km)
        min_samples (int): Minimum samples for cluster formation (default: 5)
    
    Returns:
        dict: {
            "clustered_df": DataFrame with cluster labels added,
            "n_clusters": Number of clusters found,
            "n_noise": Number of noise (isolated) satellites,
            "n_clustered": Number of satellites in clusters,
            "cluster_summary": DataFrame with cluster ID, size, mean altitude
        }
    """
    # Extract ECI coordinates for clustering
    coords = positions_df[['x', 'y', 'z']].values
    
    # Apply DBSCAN
    dbscan = DBSCAN(eps=epsilon, min_samples=min_samples)
    clusters = dbscan.fit_predict(coords)
    
    # Add cluster labels to DataFrame
    result_df = positions_df.copy()
    result_df['cluster'] = clusters
    
    # Calculate statistics
    n_clusters = len(set(clusters)) - (1 if -1 in clusters else 0)  # Exclude noise
    n_noise = list(clusters).count(-1)
    n_clustered = len(clusters) - n_noise
    
    # Generate cluster summary
    cluster_summary = None
    if n_clusters > 0:
        clustered_sats = result_df[result_df['cluster'] != -1]
        cluster_summary = clustered_sats.groupby('cluster').agg({
            'NORAD_CAT_ID': 'count',
            'altitude_km': 'mean'
        }).rename(columns={
            'NORAD_CAT_ID': 'size',
            'altitude_km': 'mean_altitude_km'
        }).sort_values('size', ascending=False)
        cluster_summary['cluster_id'] = cluster_summary.index
        cluster_summary = cluster_summary[['cluster_id', 'size', 'mean_altitude_km']]
    
    return {
        "clustered_df": result_df,
        "n_clusters": n_clusters,
        "n_noise": n_noise,
        "n_clustered": n_clustered,
        "cluster_summary": cluster_summary
    }


def run_hotspot_analysis(satellites_df, max_sats=2000, output_dir=None):
    """
    Complete hotspot analysis pipeline: propagate satellites to ECI, run DBSCAN,
    save results, and generate visualization.
    
    Parameters:
        satellites_df (pd.DataFrame): Satellite orbital elements from CelesTrak
        max_sats (int): Maximum satellites to process (default: 2000 LEO)
        output_dir (Path): Directory for outputs (default: outputs/)
    
    Returns:
        dict: Hotspot analysis results
    """
    if output_dir is None:
        output_dir = Path(__file__).parent.parent / "outputs"
    
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("=" * 60)
    print("DBSCAN HOTSPOT ANALYSIS")
    print("=" * 60)
    
    # Import propagation module
    try:
        sys.path.insert(0, str(Path(__file__).parent.parent))
        from propagation.propagator import get_all_positions
    except ImportError as e:
        print(f"Error importing propagator: {e}")
        return None
    
    # Filter LEO satellites (160-2000 km) for practical runtime
    print(f"\nTotal satellites: {len(satellites_df)}")
    
    # Calculate altitude from mean motion to filter LEO
    MU = 398600.4418
    EARTH_RADIUS = 6378
    
    satellites_df = satellites_df.copy()
    satellites_df["MEAN_MOTION"] = pd.to_numeric(satellites_df["MEAN_MOTION"], errors="coerce")
    satellites_df = satellites_df.dropna(subset=["MEAN_MOTION"])
    
    n = satellites_df["MEAN_MOTION"]
    n_rad = n * (2 * np.pi) / 86400
    a = (MU / (n_rad ** 2)) ** (1 / 3)
    satellites_df["ALTITUDE"] = a - EARTH_RADIUS
    
    leo_sats = satellites_df[(satellites_df["ALTITUDE"] >= 160) & (satellites_df["ALTITUDE"] <= 2000)]
    print(f"LEO satellites (160-2000 km): {len(leo_sats)}")
    
    # Limit to max_sats for performance
    leo_sats = leo_sats.head(max_sats)
    print(f"Processing {len(leo_sats)} satellites for DBSCAN")
    
    # Get ECI positions using SGP4 propagation
    print("\nPropagating satellites to ECI coordinates...")
    positions_df = get_all_positions(leo_sats, max_sats=max_sats)
    
    if positions_df is None or len(positions_df) == 0:
        print("Error: No positions generated")
        return None
    
    print(f"Successfully propagated {len(positions_df)} satellites")
    
    # Run DBSCAN clustering
    print("\nRunning DBSCAN clustering (epsilon=50 km, min_samples=5)...")
    hotspot_results = find_hotspots(positions_df, epsilon=50, min_samples=5)
    
    # Print results
    print(f"\n{'='*60}")
    print("DBSCAN RESULTS")
    print(f"{'='*60}")
    print(f"Hotspot clusters detected: {hotspot_results['n_clusters']}")
    print(f"Isolated satellites (noise): {hotspot_results['n_noise']}")
    print(f"Satellites in clusters: {hotspot_results['n_clustered']}")
    
    if hotspot_results['cluster_summary'] is not None and len(hotspot_results['cluster_summary']) > 0:
        print(f"\nTop 5 largest clusters:")
        for idx, row in hotspot_results['cluster_summary'].head(5).iterrows():
            print(f"  Cluster {int(row['cluster_id'])}: {int(row['size'])} satellites, "
                  f"mean altitude {row['mean_altitude_km']:.1f} km")
    
    # Find altitude range with most clustered satellites
    if hotspot_results['cluster_summary'] is not None:
        clustered_df = hotspot_results['clustered_df'][hotspot_results['clustered_df']['cluster'] != -1]
        if len(clustered_df) > 0:
            alt_range = clustered_df['altitude_km'].describe()
            print(f"\nClustered satellites altitude range: {alt_range['min']:.1f} - {alt_range['max']:.1f} km")
            print(f"Mean altitude of clustered satellites: {alt_range['mean']:.1f} km")
    
    # Save cluster assignments
    data_dir = Path(__file__).parent.parent / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    cluster_file = data_dir / "hotspot_clusters.csv"
    hotspot_results['clustered_df'].to_csv(cluster_file, index=False)
    print(f"\nSaved cluster assignments to: {cluster_file}")
    
    # Generate visualization
    print("\nGenerating altitude vs cluster visualization...")
    plt.figure(figsize=(10, 6))
    
    clustered_df = hotspot_results['clustered_df']
    noise_df = clustered_df[clustered_df['cluster'] == -1]
    cluster_df = clustered_df[clustered_df['cluster'] != -1]
    
    # Plot noise points
    if len(noise_df) > 0:
        plt.scatter(noise_df['altitude_km'], noise_df['cluster'], 
                   c='gray', alpha=0.3, s=10, label='Noise (isolated)')
    
    # Plot clustered points
    if len(cluster_df) > 0:
        scatter = plt.scatter(cluster_df['altitude_km'], cluster_df['cluster'],
                             c=cluster_df['cluster'], cmap='viridis', 
                             alpha=0.7, s=20, label='Clustered')
        plt.colorbar(scatter, label='Cluster ID')
    
    plt.xlabel('Altitude (km)')
    plt.ylabel('Cluster Label')
    plt.title('DBSCAN Orbital Hotspots: Altitude vs Cluster Assignment')
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    
    plot_file = output_dir / "dbscan_hotspots.png"
    plt.savefig(plot_file, dpi=300)
    plt.close()
    print(f"Saved visualization to: {plot_file}")
    
    print(f"\n{'='*60}")
    print("Hotspot analysis complete!")
    print(f"{'='*60}")
    
    return hotspot_results
