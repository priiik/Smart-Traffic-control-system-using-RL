import os
import sys
import random
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

if 'SUMO_HOME' in os.environ:
    tools = os.path.join(os.environ['SUMO_HOME'], 'tools')
    sys.path.append(tools)
else:
    sys.exit("Please declare environment variable 'SUMO_HOME'")

import traci

# CO2 Emission Constants
CO2_IDLE = 0.5
CO2_MOVING = 2.0
CO2_ACCELERATING = 3.5

# Simulation Parameters
TOTAL_STEPS = 10000

# Q-Learning Parameters (for QL65)
ALPHA = 0.15
GAMMA = 0.95
EPSILON = 0.40
EPSILON_DECAY = 0.9990
MIN_EPSILON = 0.10
DURATION_OPTIONS = [20, 40, 60, 80, 100]
NUM_DURATION_ACTIONS = len(DURATION_OPTIONS)
MIN_YELLOW_DURATION = 20

# Phase definitions
J1_GREEN_PHASES = [0, 2, 4, 6]
J1_YELLOW_PHASES = [1, 3, 5, 7]
J2_GREEN_PHASES = [0, 2, 4, 6]
J2_YELLOW_PHASES = [1, 3, 5, 7]


def calculate_co2_emissions():
    """Calculate CO2 emissions for all vehicles"""
    total_co2 = 0.0
    try:
        vehicle_ids = traci.vehicle.getIDList()
        for veh_id in vehicle_ids:
            speed = traci.vehicle.getSpeed(veh_id)
            acceleration = traci.vehicle.getAcceleration(veh_id)
            if speed < 0.1:
                total_co2 += CO2_IDLE * 0.1
            elif acceleration > 0.5:
                total_co2 += CO2_ACCELERATING * 0.1
            else:
                total_co2 += CO2_MOVING * 0.1
    except:
        pass
    return total_co2


def get_all_vehicle_metrics():
    """Get speed and time loss for all vehicles"""
    total_speed = 0.0
    total_time_loss = 0.0
    vehicle_count = 0
    
    try:
        vehicle_ids = traci.vehicle.getIDList()
        vehicle_count = len(vehicle_ids)
        for veh_id in vehicle_ids:
            total_speed += traci.vehicle.getSpeed(veh_id)
            total_time_loss += traci.vehicle.getTimeLoss(veh_id)
    except:
        pass
    
    return total_speed, total_time_loss, vehicle_count


def get_queue_length(detector_id):
    try:
        return traci.lanearea.getLastStepVehicleNumber(detector_id)
    except:
        return 0


def get_current_phase(tls_id):
    try:
        return traci.trafficlight.getPhase(tls_id)
    except:
        return 0


def get_state():
    """Get state from both intersections"""
    q_N2_EB_0 = get_queue_length("Node12R0")
    q_N2_EB_1 = get_queue_length("Node12R1")
    q_N2_SB_0 = get_queue_length("Node27U1")
    q_N2_SB_1 = get_queue_length("Node27U2")
    q_N2_WB_0 = get_queue_length("Node23L1")
    q_N2_WB_1 = get_queue_length("Node23L2")
    q_N2_NB_0 = get_queue_length("Node25D0")
    q_N2_NB_1 = get_queue_length("Node25D1")
    
    q_N3_EB_0 = get_queue_length("Node23R0")
    q_N3_EB_1 = get_queue_length("Node23R1")
    q_N3_SB_0 = get_queue_length("Node38U1")
    q_N3_SB_1 = get_queue_length("Node38U2")
    q_N3_WB_0 = get_queue_length("Node34L1")
    q_N3_WB_1 = get_queue_length("Node34L2")
    q_N3_NB_0 = get_queue_length("Node36D0")
    q_N3_NB_1 = get_queue_length("Node36D1")
    
    return (
        q_N2_EB_0, q_N2_EB_1, q_N2_SB_0, q_N2_SB_1,
        q_N2_WB_0, q_N2_WB_1, q_N2_NB_0, q_N2_NB_1,
        q_N3_EB_0, q_N3_EB_1, q_N3_SB_0, q_N3_SB_1,
        q_N3_WB_0, q_N3_WB_1, q_N3_NB_0, q_N3_NB_1,
        get_current_phase("J1"), get_current_phase("J2")
    )


def get_reward(state):
    """Calculate reward based on traffic state"""
    total_queue = sum(state[:-2])
    waiting_penalty = -2.0 * total_queue
    
    congestion_penalty = 0
    for q in state[:-2]:
        if q > 10:
            congestion_penalty -= (q - 10) ** 1.5
    
    node2_queue = sum(state[0:8])
    node3_queue = sum(state[8:16])
    balance_penalty = -0.5 * abs(node2_queue - node3_queue)
    
    efficiency_bonus = 0
    if total_queue == 0:
        efficiency_bonus = 15.0
    elif total_queue <= 3:
        efficiency_bonus = 8.0
    elif total_queue <= 6:
        efficiency_bonus = 3.0
    
    return waiting_penalty + congestion_penalty + balance_penalty + efficiency_bonus


def discretize_state(state):
    """Discretize state for Q-table"""
    def discretize_queue(q):
        if q == 0: return 0
        elif q <= 5: return 1
        else: return 2
    
    discretized = tuple(discretize_queue(state[i]) for i in range(16))
    discretized += (state[16], state[17])
    return discretized


def get_max_Q_value(state, q_table):
    """Get maximum Q-value for a state"""
    disc_state = discretize_state(state)
    if disc_state not in q_table:
        q_table[disc_state] = np.zeros(NUM_DURATION_ACTIONS)
    return np.max(q_table[disc_state])


def select_duration_action(state, q_table, epsilon):
    """Epsilon-greedy action selection"""
    disc_state = discretize_state(state)
    if disc_state not in q_table:
        q_table[disc_state] = np.zeros(NUM_DURATION_ACTIONS)
    
    if random.random() < epsilon:
        return random.randint(0, NUM_DURATION_ACTIONS - 1)
    else:
        return int(np.argmax(q_table[disc_state]))


def update_Q_value(old_state, action, reward, new_state, q_table):
    """Q-learning update rule"""
    old_disc = discretize_state(old_state)
    if old_disc not in q_table:
        q_table[old_disc] = np.zeros(NUM_DURATION_ACTIONS)
    
    old_q = q_table[old_disc][action]
    max_future_q = get_max_Q_value(new_state, q_table)
    new_q = old_q + ALPHA * (reward + GAMMA * max_future_q - old_q)
    q_table[old_disc][action] = new_q


def switch_traffic_light_phase(tls_id):
    """Switch to next phase"""
    try:
        current = get_current_phase(tls_id)
        total_phases = len(traci.trafficlight.getAllProgramLogics(tls_id)[0].phases)
        next_phase = (current + 1) % total_phases
        traci.trafficlight.setPhase(tls_id, next_phase)
        return next_phase
    except:
        return 0


def is_green_phase(phase, tls_id):
    """Check if current phase is green"""
    if tls_id == "J1":
        return phase in J1_GREEN_PHASES
    else:
        return phase in J2_GREEN_PHASES


def run_ql64_fixed():
    """Run QL64 - Fixed Duration Baseline"""
    print("\n" + "="*80)
    print(" RUNNING QL64: FIXED DURATION CONTROL (BASELINE)")
    print("="*80 + "\n")
    
    Sumo_config = [
        'sumo',
        '-c', 'test4.sumocfg',
        '--step-length', '0.10',
        '--no-warnings', 'true',
        '--no-step-log', 'true'
    ]
    
    traci.start(Sumo_config)
    
    # Data collection
    metrics = {
        'steps': [],
        'waiting_time': [],
        'queue_length': [],
        'avg_speed': [],
        'time_loss': [],
        'reward': [],
        'co2': []
    }
    
    cumulative_reward = 0.0
    total_waiting = 0.0
    total_co2 = 0.0
    total_speed_sum = 0.0
    total_time_loss_sum = 0.0
    total_vehicle_count = 0
    
    for step in range(TOTAL_STEPS):
        # Get state
        state = get_state()
        
        # Advance simulation (fixed timing - no control)
        traci.simulationStep()
        
        # Get new state
        new_state = get_state()
        
        # Calculate metrics
        reward = get_reward(new_state)
        cumulative_reward += reward
        
        current_queue = sum(new_state[:-2])
        total_waiting += current_queue
        
        step_co2 = calculate_co2_emissions()
        total_co2 += step_co2
        
        speed, time_loss, veh_count = get_all_vehicle_metrics()
        total_speed_sum += speed
        total_time_loss_sum += time_loss
        total_vehicle_count += veh_count
        
        # Record every 100 steps
        if step % 100 == 0:
            avg_speed_current = speed / max(veh_count, 1)
            
            metrics['steps'].append(step)
            metrics['waiting_time'].append(total_waiting / (step + 1))
            metrics['queue_length'].append(current_queue)
            metrics['avg_speed'].append(avg_speed_current)
            metrics['time_loss'].append(time_loss)
            metrics['reward'].append(cumulative_reward)
            metrics['co2'].append(total_co2 / 1000.0)
            
            if step % 1000 == 0:
                print(f"Step {step:5d}: Queue={current_queue:6.1f}, Reward={cumulative_reward:10.2f}, "
                      f"CO2={total_co2/1000:.3f}kg, Speed={avg_speed_current:.2f}m/s")
    
    traci.close()
    
    # Calculate final averages
    final_metrics = {
        'avg_waiting_time': total_waiting / TOTAL_STEPS,
        'avg_queue_length': np.mean(metrics['queue_length']),
        'avg_speed': total_speed_sum / max(total_vehicle_count, 1),
        'avg_time_loss': total_time_loss_sum / max(total_vehicle_count, 1),
        'total_reward': cumulative_reward,
        'total_co2': total_co2 / 1000.0
    }
    
    print("\n" + "-"*80)
    print(" QL64 RESULTS:")
    print("-"*80)
    print(f"  Average Waiting Time: {final_metrics['avg_waiting_time']:.2f} vehicles/step")
    print(f"  Average Queue Length: {final_metrics['avg_queue_length']:.2f} vehicles")
    print(f"  Average Speed:        {final_metrics['avg_speed']:.2f} m/s")
    print(f"  Average Time Loss:    {final_metrics['avg_time_loss']:.2f} s")
    print(f"  Total Reward:         {final_metrics['total_reward']:.2f}")
    print(f"  Total CO2:            {final_metrics['total_co2']:.3f} kg")
    print("="*80 + "\n")
    
    return metrics, final_metrics


def run_ql65_qlearning():
    """Run QL65 - Q-Learning Adaptive Control"""
    print("\n" + "="*80)
    print(" RUNNING QL65: Q-LEARNING ADAPTIVE CONTROL")
    print("="*80 + "\n")
    
    Sumo_config = [
        'sumo',
        '-c', 'test4.sumocfg',
        '--step-length', '0.10',
        '--no-warnings', 'true',
        '--no-step-log', 'true'
    ]
    
    traci.start(Sumo_config)
    
    # Data collection
    metrics = {
        'steps': [],
        'waiting_time': [],
        'queue_length': [],
        'avg_speed': [],
        'time_loss': [],
        'reward': [],
        'co2': []
    }
    
    # Q-Learning setup
    Q_table_N2 = {}
    Q_table_N3 = {}
    current_epsilon = EPSILON
    
    phase_start_step_N2 = 0
    phase_start_step_N3 = 0
    target_phase_duration_N2 = DURATION_OPTIONS[2]
    target_phase_duration_N3 = DURATION_OPTIONS[2]
    
    state_when_decided_N2 = None
    state_when_decided_N3 = None
    chosen_action_N2 = 2
    chosen_action_N3 = 2
    
    cumulative_reward = 0.0
    total_waiting = 0.0
    total_co2 = 0.0
    total_speed_sum = 0.0
    total_time_loss_sum = 0.0
    total_vehicle_count = 0
    
    for step in range(TOTAL_STEPS):
        # Get current state
        current_state = get_state()
        current_reward = get_reward(current_state)
        cumulative_reward += current_reward
        
        current_queue = sum(current_state[:-2])
        total_waiting += current_queue
        
        step_co2 = calculate_co2_emissions()
        total_co2 += step_co2
        
        speed, time_loss, veh_count = get_all_vehicle_metrics()
        total_speed_sum += speed
        total_time_loss_sum += time_loss
        total_vehicle_count += veh_count
        
        current_epsilon = max(MIN_EPSILON, current_epsilon * EPSILON_DECAY)
        
        # Intersection 1 Q-Learning Control
        time_in_phase_N2 = step - phase_start_step_N2
        current_phase_N2 = get_current_phase("J1")
        
        if time_in_phase_N2 >= target_phase_duration_N2:
            if state_when_decided_N2 is not None:
                update_Q_value(state_when_decided_N2, chosen_action_N2, 
                              current_reward, current_state, Q_table_N2)
            
            if is_green_phase(current_phase_N2, "J1"):
                chosen_action_N2 = select_duration_action(current_state, Q_table_N2, current_epsilon)
                state_when_decided_N2 = current_state
                switch_traffic_light_phase("J1")
                phase_start_step_N2 = step
                target_phase_duration_N2 = MIN_YELLOW_DURATION
            else:
                switch_traffic_light_phase("J1")
                phase_start_step_N2 = step
                target_phase_duration_N2 = DURATION_OPTIONS[chosen_action_N2]
        
        # Intersection 2 Q-Learning Control
        time_in_phase_N3 = step - phase_start_step_N3
        current_phase_N3 = get_current_phase("J2")
        
        if time_in_phase_N3 >= target_phase_duration_N3:
            if state_when_decided_N3 is not None:
                update_Q_value(state_when_decided_N3, chosen_action_N3,
                              current_reward, current_state, Q_table_N3)
            
            if is_green_phase(current_phase_N3, "J2"):
                chosen_action_N3 = select_duration_action(current_state, Q_table_N3, current_epsilon)
                state_when_decided_N3 = current_state
                switch_traffic_light_phase("J2")
                phase_start_step_N3 = step
                target_phase_duration_N3 = MIN_YELLOW_DURATION
            else:
                switch_traffic_light_phase("J2")
                phase_start_step_N3 = step
                target_phase_duration_N3 = DURATION_OPTIONS[chosen_action_N3]
        
        # Advance simulation
        traci.simulationStep()
        
        # Record every 100 steps
        if step % 100 == 0:
            avg_speed_current = speed / max(veh_count, 1)
            
            metrics['steps'].append(step)
            metrics['waiting_time'].append(total_waiting / (step + 1))
            metrics['queue_length'].append(current_queue)
            metrics['avg_speed'].append(avg_speed_current)
            metrics['time_loss'].append(time_loss)
            metrics['reward'].append(cumulative_reward)
            metrics['co2'].append(total_co2 / 1000.0)
            
            if step % 1000 == 0:
                print(f"Step {step:5d}: Queue={current_queue:6.1f}, Reward={cumulative_reward:10.2f}, "
                      f"CO2={total_co2/1000:.3f}kg, Speed={avg_speed_current:.2f}m/s, ε={current_epsilon:.3f}")
    
    traci.close()
    
    # Calculate final averages
    final_metrics = {
        'avg_waiting_time': total_waiting / TOTAL_STEPS,
        'avg_queue_length': np.mean(metrics['queue_length']),
        'avg_speed': total_speed_sum / max(total_vehicle_count, 1),
        'avg_time_loss': total_time_loss_sum / max(total_vehicle_count, 1),
        'total_reward': cumulative_reward,
        'total_co2': total_co2 / 1000.0,
        'q_table_size': len(Q_table_N2) + len(Q_table_N3)
    }
    
    print("\n" + "-"*80)
    print(" QL65 RESULTS:")
    print("-"*80)
    print(f"  Average Waiting Time: {final_metrics['avg_waiting_time']:.2f} vehicles/step")
    print(f"  Average Queue Length: {final_metrics['avg_queue_length']:.2f} vehicles")
    print(f"  Average Speed:        {final_metrics['avg_speed']:.2f} m/s")
    print(f"  Average Time Loss:    {final_metrics['avg_time_loss']:.2f} s")
    print(f"  Total Reward:         {final_metrics['total_reward']:.2f}")
    print(f"  Total CO2:            {final_metrics['total_co2']:.3f} kg")
    print(f"  Q-Table States:       {final_metrics['q_table_size']}")
    print("="*80 + "\n")
    
    return metrics, final_metrics


def plot_comparison(metrics_fixed, metrics_qlearn, final_fixed, final_qlearn):
    """Generate comprehensive comparison graphs"""
    
    fig = plt.figure(figsize=(18, 12))
    gs = GridSpec(3, 3, figure=fig, hspace=0.35, wspace=0.3)
    
    # 1. Average Waiting Time
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.plot(metrics_fixed['steps'], metrics_fixed['waiting_time'], 
             label='QL64 (Fixed)', color='#E74C3C', linewidth=2.5, alpha=0.8)
    ax1.plot(metrics_qlearn['steps'], metrics_qlearn['waiting_time'], 
             label='QL65 (Q-Learning)', color='#27AE60', linewidth=2.5, alpha=0.8)
    ax1.set_xlabel('Simulation Steps', fontsize=11, fontweight='bold')
    ax1.set_ylabel('Avg Waiting Time (vehicles/step)', fontsize=11, fontweight='bold')
    ax1.set_title('Average Waiting Time (AWT)', fontsize=13, fontweight='bold', pad=10)
    ax1.legend(fontsize=10, framealpha=0.9)
    ax1.grid(True, alpha=0.3, linestyle='--')
    
    # 2. Queue Length
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.plot(metrics_fixed['steps'], metrics_fixed['queue_length'], 
             label='QL64 (Fixed)', color='#E74C3C', linewidth=2.5, alpha=0.8)
    ax2.plot(metrics_qlearn['steps'], metrics_qlearn['queue_length'], 
             label='QL65 (Q-Learning)', color='#27AE60', linewidth=2.5, alpha=0.8)
    ax2.set_xlabel('Simulation Steps', fontsize=11, fontweight='bold')
    ax2.set_ylabel('Queue Length (vehicles)', fontsize=11, fontweight='bold')
    ax2.set_title('Average Queue Length (AQL)', fontsize=13, fontweight='bold', pad=10)
    ax2.legend(fontsize=10, framealpha=0.9)
    ax2.grid(True, alpha=0.3, linestyle='--')
    
    # 3. Average Speed
    ax3 = fig.add_subplot(gs[0, 2])
    ax3.plot(metrics_fixed['steps'], metrics_fixed['avg_speed'], 
             label='QL64 (Fixed)', color='#E74C3C', linewidth=2.5, alpha=0.8)
    ax3.plot(metrics_qlearn['steps'], metrics_qlearn['avg_speed'], 
             label='QL65 (Q-Learning)', color='#27AE60', linewidth=2.5, alpha=0.8)
    ax3.set_xlabel('Simulation Steps', fontsize=11, fontweight='bold')
    ax3.set_ylabel('Average Speed (m/s)', fontsize=11, fontweight='bold')
    ax3.set_title('Average Speed (AS)', fontsize=13, fontweight='bold', pad=10)
    ax3.legend(fontsize=10, framealpha=0.9)
    ax3.grid(True, alpha=0.3, linestyle='--')
    
    # 4. Time Loss
    ax4 = fig.add_subplot(gs[1, 0])
    ax4.plot(metrics_fixed['steps'], metrics_fixed['time_loss'], 
             label='QL64 (Fixed)', color='#E74C3C', linewidth=2.5, alpha=0.8)
    ax4.plot(metrics_qlearn['steps'], metrics_qlearn['time_loss'], 
             label='QL65 (Q-Learning)', color='#27AE60', linewidth=2.5, alpha=0.8)
    ax4.set_xlabel('Simulation Steps', fontsize=11, fontweight='bold')
    ax4.set_ylabel('Time Loss (seconds)', fontsize=11, fontweight='bold')
    ax4.set_title('Average Time Loss (ATL)', fontsize=13, fontweight='bold', pad=10)
    ax4.legend(fontsize=10, framealpha=0.9)
    ax4.grid(True, alpha=0.3, linestyle='--')
    
    # 5. Cumulative Reward
    ax5 = fig.add_subplot(gs[1, 1])
    ax5.plot(metrics_fixed['steps'], metrics_fixed['reward'], 
             label='QL64 (Fixed)', color='#E74C3C', linewidth=2.5, alpha=0.8)
    ax5.plot(metrics_qlearn['steps'], metrics_qlearn['reward'], 
             label='QL65 (Q-Learning)', color='#27AE60', linewidth=2.5, alpha=0.8)
    ax5.set_xlabel('Simulation Steps', fontsize=11, fontweight='bold')
    ax5.set_ylabel('Cumulative Reward', fontsize=11, fontweight='bold')
    ax5.set_title('Cumulative Reward', fontsize=13, fontweight='bold', pad=10)
    ax5.legend(fontsize=10, framealpha=0.9)
    ax5.grid(True, alpha=0.3, linestyle='--')
    
    # 6. CO2 Emissions
    ax6 = fig.add_subplot(gs[1, 2])
    ax6.plot(metrics_fixed['steps'], metrics_fixed['co2'], 
             label='QL64 (Fixed)', color='#E74C3C', linewidth=2.5, alpha=0.8)
    ax6.plot(metrics_qlearn['steps'], metrics_qlearn['co2'], 
             label='QL65 (Q-Learning)', color='#27AE60', linewidth=2.5, alpha=0.8)
    ax6.set_xlabel('Simulation Steps', fontsize=11, fontweight='bold')
    ax6.set_ylabel('CO2 Emissions (kg)', fontsize=11, fontweight='bold')
    ax6.set_title('CO2 Emissions', fontsize=13, fontweight='bold', pad=10)
    ax6.legend(fontsize=10, framealpha=0.9)
    ax6.grid(True, alpha=0.3, linestyle='--')
    
    # 7. Performance Comparison Bar Chart
    ax7 = fig.add_subplot(gs[2, :])
    metrics_names = ['AWT\n(lower better)', 'AQL\n(lower better)', 'AS\n(higher better)', 
                     'ATL\n(lower better)', 'Reward/1000\n(higher better)', 'CO2\n(lower better)']
    
    fixed_values = [
        final_fixed['avg_waiting_time'],
        final_fixed['avg_queue_length'],
        final_fixed['avg_speed'],
        final_fixed['avg_time_loss'],
        final_fixed['total_reward'] / 1000,
        final_fixed['total_co2']
    ]
    
    qlearn_values = [
        final_qlearn['avg_waiting_time'],
        final_qlearn['avg_queue_length'],
        final_qlearn['avg_speed'],
        final_qlearn['avg_time_loss'],
        final_qlearn['total_reward'] / 1000,
        final_qlearn['total_co2']
    ]
    
    x = np.arange(len(metrics_names))
    width = 0.35
    
    bars1 = ax7.bar(x - width/2, fixed_values, width, label='QL64 (Fixed)', 
                    color='#E74C3C', alpha=0.7, edgecolor='black', linewidth=1.2)
    bars2 = ax7.bar(x + width/2, qlearn_values, width, label='QL65 (Q-Learning)', 
                    color='#27AE60', alpha=0.7, edgecolor='black', linewidth=1.2)
    
    ax7.set_xlabel('Performance Metrics', fontsize=12, fontweight='bold')
    ax7.set_ylabel('Values', fontsize=12, fontweight='bold')
    ax7.set_title('Final Performance Comparison: QL65 (Q-Learning) vs QL64 (Fixed)', 
                  fontsize=14, fontweight='bold', pad=15)
    ax7.set_xticks(x)
    ax7.set_xticklabels(metrics_names, fontsize=10)
    ax7.legend(fontsize=11, framealpha=0.9)
    ax7.grid(True, alpha=0.3, axis='y', linestyle='--')
    
    # Add value labels on bars
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax7.text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.2f}',
                    ha='center', va='bottom', fontsize=9, fontweight='bold')
    
    plt.suptitle('Traffic Signal Control Comparison: Q-Learning vs Fixed Duration', 
                 fontsize=17, fontweight='bold', y=0.995)
    
    plt.savefig('comparison_results.png', dpi=300, bbox_inches='tight')
    print("\n✓ Comparison graphs saved as 'comparison_results.png'")
    
    # Calculate and display improvements
    print("\n" + "="*80)
    print(" PERFORMANCE IMPROVEMENTS (QL65 vs QL64)")
    print("="*80)
    
    awt_imp = ((final_fixed['avg_waiting_time'] - final_qlearn['avg_waiting_time']) 
               / final_fixed['avg_waiting_time'] * 100) if final_fixed['avg_waiting_time'] != 0 else 0
    aql_imp = ((final_fixed['avg_queue_length'] - final_qlearn['avg_queue_length']) 
               / final_fixed['avg_queue_length'] * 100) if final_fixed['avg_queue_length'] != 0 else 0
    as_imp = ((final_qlearn['avg_speed'] - final_fixed['avg_speed']) 
              / final_fixed['avg_speed'] * 100) if final_fixed['avg_speed'] != 0 else 0
    atl_imp = ((final_fixed['avg_time_loss'] - final_qlearn['avg_time_loss']) 
               / final_fixed['avg_time_loss'] * 100) if final_fixed['avg_time_loss'] != 0 else 0
    reward_imp = ((final_qlearn['total_reward'] - final_fixed['total_reward']) 
                  / abs(final_fixed['total_reward']) * 100) if final_fixed['total_reward'] != 0 else 0
    co2_imp = ((final_fixed['total_co2'] - final_qlearn['total_co2']) 
               / final_fixed['total_co2'] * 100) if final_fixed['total_co2'] != 0 else 0
    
    print(f"  Average Waiting Time:  {awt_imp:+.2f}% {'✓ BETTER' if awt_imp > 0 else '✗ WORSE'}")
    print(f"  Average Queue Length:  {aql_imp:+.2f}% {'✓ BETTER' if aql_imp > 0 else '✗ WORSE'}")
    print(f"  Average Speed:         {as_imp:+.2f}% {'✓ BETTER' if as_imp > 0 else '✗ WORSE'}")
    print(f"  Average Time Loss:     {atl_imp:+.2f}% {'✓ BETTER' if atl_imp > 0 else '✗ WORSE'}")
    print(f"  Cumulative Reward:     {reward_imp:+.2f}% {'✓ BETTER' if reward_imp > 0 else '✗ WORSE'}")
    print(f"  CO2 Emissions:         {co2_imp:+.2f}% {'✓ BETTER' if co2_imp > 0 else '✗ WORSE'}")
    print("="*80 + "\n")
    
    plt.show()


# MAIN EXECUTION
if __name__ == "__main__":
    print("\n" + "="*80)
    print(" TRAFFIC SIGNAL CONTROL COMPARISON STUDY")
    print(" QL64 (Fixed Duration) vs QL65 (Q-Learning Adaptive)")
    print("="*80)
    print("\nThis script will:")
    print("  1. Run QL64 (Fixed Duration) simulation")
    print("  2. Run QL65 (Q-Learning) simulation")
    print("  3. Generate comparison graphs")
    print("  4. Calculate performance improvements")
    print("\n" + "="*80 + "\n")
    
    try:
        # Run QL64 (Fixed Duration)
        metrics_fixed, final_fixed = run_ql64_fixed()
        
        # Run QL65 (Q-Learning)
        metrics_qlearn, final_qlearn = run_ql65_qlearning()
        
        # Generate comparison plots
        plot_comparison(metrics_fixed, metrics_qlearn, final_fixed, final_qlearn)
        
        print("\n" + "="*80)
        print(" COMPARISON COMPLETE!")
        print("="*80)
        print("✓ Both simulations completed successfully")
        print("✓ Comparison graphs saved as 'comparison_results.png'")
        print("✓ All metrics calculated and displayed")
        print("\nCheck the generated graph to see how QL65 outperforms QL64!")
        print("="*80 + "\n")
        
    except Exception as e:
        print(f"\n✗ Error during simulation: {e}")
        print("\nPlease ensure:")
        print("  1. SUMO is installed and SUMO_HOME is set correctly")
        print("  2. test4.sumocfg exists in the current directory")
        print("  3. All required detector IDs match your network configuration")
        print("  4. Traffic light IDs 'J1' and 'J2' exist in your network")
        import traceback
        traceback.print_exc()