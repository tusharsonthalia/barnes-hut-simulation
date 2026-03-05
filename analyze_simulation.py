import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
import glob
import re
from pathlib import Path
import pandas as pd

def parse_filename(filename):
    match = re.search(r'nBodies_(\d+)_iter_(\d+)_theta_([\d\.]+)\.json', filename)
    if match:
        return {
            'nBodies': int(match.group(1)),
            'iter': int(match.group(2)),
            'theta': float(match.group(3))
        }
    return None

def parse_config_key(config_key):
    match = re.search(r'nBodies_(\d+)_theta_([\d\.]+)', config_key)
    if match:
        return {
            'nBodies': int(match.group(1)),
            'theta': float(match.group(2))
        }
    return None

def load_simulation_data(filename):
    with open(filename, 'r') as f:
        data = json.load(f)
    return data


def extract_particle_arrays(data):
    iterations = data['iterations']
    n_iters = len(iterations)
    n_particles = len(iterations[0]['particles'])

    positions = np.zeros((n_iters, n_particles, 2))
    velocities = np.zeros((n_iters, n_particles, 2))
    forces = np.zeros((n_iters, n_particles, 2))

    for i, iter_data in enumerate(iterations):
        for j, particle in enumerate(iter_data['particles']):
            positions[i, j, 0] = particle['x']
            positions[i, j, 1] = particle['y']
            velocities[i, j, 0] = particle['vx']
            velocities[i, j, 1] = particle['vy']
            forces[i, j, 0] = particle['fx']
            forces[i, j, 1] = particle['fy']

    return positions, velocities, forces


def compute_accuracy_metrics(barnes_pos, barnes_vel, barnes_force, brute_pos, brute_vel, brute_force):
    # Position errors
    pos_diff = barnes_pos - brute_pos
    position_errors_per_particle = np.sqrt(np.sum(pos_diff**2, axis=2))
    position_errors = np.sqrt(np.mean(position_errors_per_particle**2, axis=1))
    max_position_errors = np.max(position_errors_per_particle, axis=1)

    # Velocity errors
    vel_diff = barnes_vel - brute_vel
    velocity_errors_per_particle = np.sqrt(np.sum(vel_diff**2, axis=2))
    velocity_errors = np.sqrt(np.mean(velocity_errors_per_particle**2, axis=1))

    # Force errors
    force_diff = barnes_force - brute_force
    force_errors_per_particle = np.sqrt(np.sum(force_diff**2, axis=2))
    rms_force_error = np.sqrt(np.mean(force_errors_per_particle**2, axis=1))
    max_force_error = np.max(force_errors_per_particle, axis=1)             

    # Relative position errors
    brute_pos_magnitude = np.sqrt(np.sum(brute_pos**2, axis=2))
    relative_pos_errors = position_errors_per_particle / (brute_pos_magnitude + 1e-10)
    mean_relative_errors = np.mean(relative_pos_errors, axis=1)

    return {
        'rms_position': position_errors,
        'rms_velocity': velocity_errors,
        'max_position': max_position_errors,
        'rms_force': rms_force_error,
        'max_force': max_force_error,
        'mean_relative_position': mean_relative_errors
    }

def plot_accuracy_by_theta_and_n(all_metrics, metric_name='rms_position', output_dir='output'):
    # lists to collect data
    records = []

    for config_key, metrics in all_metrics.items():
        params = parse_config_key(config_key) 
        if params is None:
            continue

        metric_values = metrics.get(metric_name)
        if metric_values is None:
            continue

        final_value = metric_values[-1]

        records.append({
            'nBodies': params['nBodies'],
            'theta': params['theta'],
            metric_name: final_value
        })

    df = pd.DataFrame.from_records(records)

    pivot_df = df.pivot(index='theta', columns='nBodies', values=metric_name)
    pivot_df = pivot_df.sort_index()

    plt.figure(figsize=(10,6))
    for col in pivot_df.columns:
        plt.plot(pivot_df.index, pivot_df[col], marker='o', label=f'N = {col}')

    plt.xlabel('Theta (θ)', fontsize=12)
    plt.ylabel(f'Final Iteration {metric_name.replace("_", " ").title()}', fontsize=12)
    plt.title(f'Accuracy Comparison: {metric_name.replace("_", " ").title()} vs Theta', fontsize=14, fontweight='bold')
    plt.legend(title='Number of Bodies', fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.yscale('log')

    filename = f'{output_dir}/accuracy/accuracy_vs_theta_{metric_name}.png'
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Plot saved to: {filename}")


def animate_particles(barnes_pos, brute_pos=None, output_file='particle_animation.gif', 
                     skip_frames=5, fps=30, dpi=80):
    n_iters = barnes_pos.shape[0]
    frame_indices = np.arange(0, n_iters, skip_frames)

    fig, ax = plt.subplots(figsize=(8, 8), dpi=dpi)

    ax.set_xlim(-2, 2)
    ax.set_ylim(-2, 2)
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.3)

    if brute_pos is not None:
        scatter_barnes = ax.scatter([], [], c='blue', s=5, alpha=0.6, label='Barnes-Hut')
        scatter_brute = ax.scatter([], [], c='red', s=5, alpha=0.6, label='Brute Force')
        ax.legend(loc='upper right', fontsize=10)
    else:
        scatter_barnes = ax.scatter([], [], c='blue', s=8, alpha=0.7, label='Particles')
        ax.legend(loc='upper right', fontsize=10)

    title = ax.text(0.5, 1.02, '', transform=ax.transAxes, 
                   ha='center', fontsize=12, fontweight='bold')

    def init():
        scatter_barnes.set_offsets(np.empty((0, 2)))
        if brute_pos is not None:
            scatter_brute.set_offsets(np.empty((0, 2)))
            return scatter_barnes, scatter_brute, title
        return scatter_barnes, title

    def update(frame_idx):
        iter_num = frame_indices[frame_idx]
        scatter_barnes.set_offsets(barnes_pos[iter_num])
        
        if brute_pos is not None:
            scatter_brute.set_offsets(brute_pos[iter_num])
        
        title.set_text(f'Iteration {iter_num}/{n_iters-1}')
        
        if brute_pos is not None:
            return scatter_barnes, scatter_brute, title
        return scatter_barnes, title

    anim = FuncAnimation(fig, update, init_func=init, 
                        frames=len(frame_indices), 
                        interval=1000/fps, blit=True)

    print(f"  Creating animation with {len(frame_indices)} frames at {fps} fps...")
    writer = PillowWriter(fps=fps)
    anim.save(output_file, writer=writer)
    print(f"  Animation saved: {output_file}")
    plt.close()


def main():
    print("="*80)
    print("Barnes-Hut N-Body Simulation Analysis")
    print("="*80)

    input_dir = 'output'
    output_dir = 'performance'
    animations_dir = f'{output_dir}/animations'
    Path(animations_dir).mkdir(parents=True, exist_ok=True)

    # Barnes-Hut files
    barnes_files = glob.glob(f'{input_dir}/barnes_hut_output_*.json')
    
    if not barnes_files:
        print("No simulation files found!")
        return
    
    print(f"\nFound {len(barnes_files)} Barnes-Hut simulation files")
    
    configurations = {}
    for barnes_file in barnes_files:
        params = parse_filename(barnes_file)
        if params:
            config_key = f"nBodies_{params['nBodies']}_theta_{params['theta']}"
            configurations[config_key] = {
                'params': params,
                'barnes_file': barnes_file,
                'brute_file': barnes_file.replace('barnes_hut', 'brute_force')
            }
    
    print(f"Processing {len(configurations)} unique configurations...\n")
    
    all_metrics = {}

    for config_key, config in configurations.items():
        params = config['params']
        print(f"\n{'='*80}")
        print(f"Configuration: N={params['nBodies']}, Iterations={params['iter']}, θ={params['theta']}")
        print(f"{'='*80}")
        
        # Barnes-Hut data
        print("Loading Barnes-Hut data...")
        barnes_data = load_simulation_data(config['barnes_file'])
        barnes_pos, barnes_vel, barnes_force  = extract_particle_arrays(barnes_data)
        print(f"  {barnes_pos.shape[0]} iterations, {barnes_pos.shape[1]} particles")
        
        # Brute Force data
        brute_pos, brute_vel = None, None
        if Path(config['brute_file']).exists():
            print("Loading Brute Force data...")
            brute_data = load_simulation_data(config['brute_file'])
            brute_pos, brute_vel, brute_force  = extract_particle_arrays(brute_data)
            print(f"  {brute_pos.shape[0]} iterations, {brute_pos.shape[1]} particles")
            
            # Accuracy metrics
            print("Computing accuracy metrics...")
            metrics = compute_accuracy_metrics(barnes_pos, barnes_vel, barnes_force, brute_pos, brute_vel, brute_force)
            all_metrics[config_key] = metrics
        
        # Animations
        base_name = f"{animations_dir}/{config_key}"
        print("Creating animations...")
        animate_particles(
            barnes_pos, None, 
            output_file=f'{base_name}_barnes.gif',
            skip_frames=2, fps=24, dpi=60
        )
        
        if brute_pos is not None:
            animate_particles(
                brute_pos, None, 
                output_file=f'{base_name}_brute.gif',
                skip_frames=2, fps=24, dpi=60
            )
            
            animate_particles(
                barnes_pos, brute_pos, 
                output_file=f'{base_name}_comparison.gif',
                skip_frames=2, fps=24, dpi=60
            )
    
    # Accuracy plots
    if all_metrics:
        print(f"\n{'='*80}")
        print("Generating combined accuracy comparison plots...")
        print(f"{'='*80}")
        metrics_to_plot = ['rms_position', 'rms_velocity', 'max_position', 'mean_relative_position', 'rms_force', 'max_force']
        for metric in metrics_to_plot:
            plot_accuracy_by_theta_and_n(all_metrics, metric_name=metric, output_dir=output_dir)
            
    
    print(f"\n{'='*80}")
    print("Analysis complete!")
    print(f"{'='*80}")
    print(f"\nGenerated files:")
    print(f"  - Animations: {animations_dir}/")
    print(f"  - Accuracy plots: {output_dir}/accuracy/accuracy_all_configurations.png")
    print()


if __name__ == "__main__":
    main()
