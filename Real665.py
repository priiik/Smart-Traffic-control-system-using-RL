import os
import sys
import random
import numpy as np
import matplotlib.pyplot as plt

if 'SUMO_HOME' in os.environ:
    tools = os.path.join(os.environ['SUMO_HOME'], 'tools')
    sys.path.append(tools)
else:
    sys.exit("Please declare environment variable 'SUMO_HOME'")

import traci

Sumo_config = [
    'sumo-gui',
    '-c', 'real_jinan.sumocfg',
    '--step-length', '0.10',
    '--delay', '150',
    '--lateral-resolution', '0.2'
]

traci.start(Sumo_config)
traci.gui.setSchema("View #0", "real world")

TLS_J1 = "355817296"  # Junction 1 - Traffic light ID
TLS_J2 = "472656466"  # Junction 2 - Traffic light ID

# REAL DETECTOR IDS FROM real_jinan.add.xml
# Junction 1 (355817296) - Detectors on lane 554903287 (3 lanes coming from east)
DET_N2_EB_0 = "det_0"  # Lane 554903287_0
DET_N2_EB_1 = "det_1"  # Lane 554903287_1
DET_N2_WB_0 = "det_2"  # Lane 554903287_2 (using as westbound)
DET_N2_WB_1 = "det_0"  # Reuse (limited detectors)
DET_N2_NB_0 = "det_1"  # Reuse
DET_N2_NB_1 = "det_2"  # Reuse
DET_N2_SB_0 = "det_0"  # Reuse
DET_N2_SB_1 = "det_1"  # Reuse

# Junction 2 (472656466) - Has multiple approach detectors
DET_N3_EB_0 = "det_3"  # Lane 31781493_0
DET_N3_EB_1 = "det_4"  # Lane 31781493_1
DET_N3_WB_0 = "det_5"  # Lane 31781493_2
DET_N3_WB_1 = "det_6"  # Lane 443816455_0
DET_N3_NB_0 = "det_7"  # Lane 554903289_0
DET_N3_NB_1 = "det_3"  # Reuse
DET_N3_SB_0 = "det_4"  # Reuse
DET_N3_SB_1 = "det_5"  # Reuse
# Queue Lengths for NODE 2 (Intersection 1)
q_N2_EB_0, q_N2_EB_1 = 0, 0
q_N2_SB_0, q_N2_SB_1 = 0, 0
q_N2_WB_0, q_N2_WB_1 = 0, 0
q_N2_NB_0, q_N2_NB_1 = 0, 0

# Queue Lengths for NODE 3 (Intersection 2)
q_N3_EB_0, q_N3_EB_1 = 0, 0
q_N3_SB_0, q_N3_SB_1 = 0, 0
q_N3_WB_0, q_N3_WB_1 = 0, 0
q_N3_NB_0, q_N3_NB_1 = 0, 0

# Q-Learning Hyperparameters
TOTAL_STEPS = 10000
ALPHA = 0.15          # Learning rate
GAMMA = 0.95          # Discount factor
EPSILON = 0.40        # Initial exploration rate
EPSILON_DECAY = 0.9990
MIN_EPSILON = 0.10    # Minimum exploration rate
current_epsilon = EPSILON

# DYNAMIC DURATION ACTION SPACE
# Actions represent green phase durations
DURATION_OPTIONS = [20, 40, 60, 80, 100]  # 2s, 4s, 6s, 8s, 10s
NUM_DURATION_ACTIONS = len(DURATION_OPTIONS)

# Separate Q-tables for each intersection (Multi-agent approach)
Q_table_N2 = {}
Q_table_N3 = {}

# Phase tracking
MIN_YELLOW_DURATION = 20  # 2 seconds (safety requirement)
current_phase_N2 = 0
current_phase_N3 = 0
phase_start_step_N2 = 0
phase_start_step_N3 = 0
target_phase_duration_N2 = DURATION_OPTIONS[2]
target_phase_duration_N3 = DURATION_OPTIONS[2]

# State tracking for Q-learning updates
state_when_decided_N2 = None
state_when_decided_N3 = None
chosen_action_N2 = 2
chosen_action_N3 = 2

# Phase definitions based on real network structure
# Junction 355817296 has 3 phases: G, y, r
J1_GREEN_PHASES = [0]
J1_YELLOW_PHASES = [1]
J1_RED_PHASES = [2]

# Junction 472656466 has 4 phases with pattern: rrrrGgG, rrrryyy, GGGGrrr, yyyyrrr
J2_GREEN_PHASES = [0, 2]  # Phases with green lights
J2_YELLOW_PHASES = [1, 3]  # Phases with yellow lights


def get_queue_length(detector_id):
    """Get number of vehicles from lane area detector"""
    try:
        return traci.lanearea.getLastStepVehicleNumber(detector_id)
    except:
        return 0

def get_waiting_time(detector_id):
    """Get total waiting time for vehicles in detector area"""
    try:
        # Accumulated waiting time of all vehicles
        return traci.lanearea.getLastStepHaltingNumber(detector_id)
    except:
        return 0

def get_current_phase(tls_id):
    """Get current phase index of traffic light"""
    return traci.trafficlight.getPhase(tls_id)

def get_state():
    """
    Get current state from BOTH intersections
    State includes: queue lengths (16 values) + current phases (2 values)
    """
    global q_N2_EB_0, q_N2_EB_1, q_N2_SB_0, q_N2_SB_1
    global q_N2_WB_0, q_N2_WB_1, q_N2_NB_0, q_N2_NB_1
    global q_N3_EB_0, q_N3_EB_1, q_N3_SB_0, q_N3_SB_1
    global q_N3_WB_0, q_N3_WB_1, q_N3_NB_0, q_N3_NB_1
    
    # NODE 2 DETECTORS (Intersection 1)
    q_N2_EB_0 = get_queue_length(DET_N2_EB_0)
    q_N2_EB_1 = get_queue_length(DET_N2_EB_1)
    q_N2_SB_0 = get_queue_length(DET_N2_SB_0)
    q_N2_SB_1 = get_queue_length(DET_N2_SB_1)
    q_N2_WB_0 = get_queue_length(DET_N2_WB_0)
    q_N2_WB_1 = get_queue_length(DET_N2_WB_1)
    q_N2_NB_0 = get_queue_length(DET_N2_NB_0)
    q_N2_NB_1 = get_queue_length(DET_N2_NB_1)
    
    q_N3_EB_0 = get_queue_length(DET_N3_EB_0)
    q_N3_EB_1 = get_queue_length(DET_N3_EB_1)
    q_N3_SB_0 = get_queue_length(DET_N3_SB_0)
    q_N3_SB_1 = get_queue_length(DET_N3_SB_1)
    q_N3_WB_0 = get_queue_length(DET_N3_WB_0)
    q_N3_WB_1 = get_queue_length(DET_N3_WB_1)
    q_N3_NB_0 = get_queue_length(DET_N3_NB_0)
    q_N3_NB_1 = get_queue_length(DET_N3_NB_1)

    
    return (
        q_N2_EB_0, q_N2_EB_1, q_N2_SB_0, q_N2_SB_1,
        q_N2_WB_0, q_N2_WB_1, q_N2_NB_0, q_N2_NB_1,
        q_N3_EB_0, q_N3_EB_1, q_N3_SB_0, q_N3_SB_1,
        q_N3_WB_0, q_N3_WB_1, q_N3_NB_0, q_N3_NB_1,
        get_current_phase(TLS_J1), get_current_phase(TLS_J2)
    )

def discretize_state(state):
    """
    Discretize continuous state for Q-table
    Simplified binning: 0, 1-5, 6+ vehicles
    """
    def discretize_queue(q):
        if q == 0: return 0
        elif q <= 5: return 1
        else: return 2  # 6+ vehicles
    
    discretized = tuple(discretize_queue(state[i]) for i in range(16))
    discretized += (state[16], state[17])
    return discretized

def get_reward(state):
    """
    Reward function based on project objectives:
    1. Minimize waiting time (queue lengths)
    2. Reduce congestion (heavy penalty for long queues)
    3. Balance load between intersections
    """
    total_queue = sum(state[:-2])
    
    # Primary penalty: waiting time (proportional to queue length)
    waiting_penalty = -2.0 * total_queue
    
    # Congestion penalty: exponential for very long queues
    congestion_penalty = 0
    for q in state[:-2]:
        if q > 10:
            congestion_penalty -= (q - 10) ** 1.5
    
    # Load balancing: encourage even distribution
    node2_queue = sum(state[0:8])
    node3_queue = sum(state[8:16])
    balance_penalty = -0.5 * abs(node2_queue - node3_queue)
    
    # Rewards for efficient states
    efficiency_bonus = 0
    if total_queue == 0:
        efficiency_bonus = 15.0  # All lanes clear
    elif total_queue <= 3:
        efficiency_bonus = 8.0   # Very light traffic
    elif total_queue <= 6:
        efficiency_bonus = 3.0   # Moderate traffic
    
    total_reward = waiting_penalty + congestion_penalty + balance_penalty + efficiency_bonus
    
    return total_reward

def get_max_Q_value(state, q_table):
    """Get maximum Q-value for a state"""
    disc_state = discretize_state(state)
    if disc_state not in q_table:
        q_table[disc_state] = np.zeros(NUM_DURATION_ACTIONS)
    return np.max(q_table[disc_state])

def get_Q_values(state, q_table):
    """Get all Q-values for a state"""
    disc_state = discretize_state(state)
    if disc_state not in q_table:
        q_table[disc_state] = np.zeros(NUM_DURATION_ACTIONS)
    return q_table[disc_state]

def select_duration_action(state, q_table):
    """
    Epsilon-greedy action selection
    Exploration: try random durations
    Exploitation: use best learned duration
    """
    disc_state = discretize_state(state)
    
    if disc_state not in q_table:
        q_table[disc_state] = np.zeros(NUM_DURATION_ACTIONS)
    
    if random.random() < current_epsilon:
        # Exploration
        return random.randint(0, NUM_DURATION_ACTIONS - 1)
    else:
        # Exploitation
        return int(np.argmax(q_table[disc_state]))

def update_Q_value(old_state, action, reward, new_state, q_table):
    """Q-learning update rule"""
    old_disc = discretize_state(old_state)
    
    if old_disc not in q_table:
        q_table[old_disc] = np.zeros(NUM_DURATION_ACTIONS)
    
    old_q = q_table[old_disc][action]
    max_future_q = get_max_Q_value(new_state, q_table)
    
    # Q(s,a) ← Q(s,a) + α[r + γ·max Q(s',a') - Q(s,a)]
    new_q = old_q + ALPHA * (reward + GAMMA * max_future_q - old_q)
    q_table[old_disc][action] = new_q

def switch_traffic_light_phase(tls_id):
    """Switch to next phase in cycle"""
    current = get_current_phase(tls_id)
    total_phases = len(traci.trafficlight.getAllProgramLogics(tls_id)[0].phases)
    next_phase = (current + 1) % total_phases
    traci.trafficlight.setPhase(tls_id, next_phase)
    return next_phase

def is_green_phase(phase, tls_id):
    """Check if current phase is a green phase"""
    if tls_id == TLS_J1:  # "355817296"
        return phase in J1_GREEN_PHASES
    elif tls_id == TLS_J2:  # "472656466"
        return phase in J2_GREEN_PHASES
    else:
        return False

def get_duration_seconds(action_index):
    """Convert action index to seconds"""
    return DURATION_OPTIONS[action_index] / 10.0


# main training loop
print("\n" + "="*80)
print(" SMART TRAFFIC SIGNAL CONTROL SYSTEM")
print("="*80)
print(" Q-Learning Based Adaptive Traffic Signal Control")
print(" Multi-Intersection Network with Dynamic Duration Control")
print("="*80)
print(f"  Dataset: Real-World (Jinan, China - OpenStreetMap)")
print(f"  Network: 2 Signalized Intersections, 8 Lane Detectors")
print("="*80)
print(f"  Duration Options: {[f'{d/10}s' for d in DURATION_OPTIONS]}")
print(f"  Learning Rate: {ALPHA}")
print(f"  Discount Factor: {GAMMA}")
print(f"  Initial Exploration: {EPSILON}")
print(f"  Training Steps: {TOTAL_STEPS}")
print("="*80 + "\n")

# Performance Metrics Collection
step_history = []
reward_history = []
total_queue_history = []
node2_queue_history = []
node3_queue_history = []
waiting_time_history = []
cumulative_reward = 0.0
total_waiting_time = 0.0
total_stops = 0

# Action statistics
duration_stats_N2 = {i: 0 for i in range(NUM_DURATION_ACTIONS)}
duration_stats_N3 = {i: 0 for i in range(NUM_DURATION_ACTIONS)}

# Training loop
for step in range(TOTAL_STEPS):
    current_step = step
    
    # Get current state
    current_state = get_state()
    current_reward = get_reward(current_state)
    cumulative_reward += current_reward
    
    # Track waiting time (proxy for fuel efficiency)
    current_waiting = sum(current_state[:-2])
    total_waiting_time += current_waiting
    
    # Track actions
    action_taken = 0  # 0=none, 1=N2 only, 2=N3 only, 3=both
    n2_switched = False
    n3_switched = False
    
    #INTERSECTION 1 CONTROL
    time_in_current_phase_N2 = step - phase_start_step_N2
    current_phase_N2 = get_current_phase(TLS_J1)
    current_epsilon = max(MIN_EPSILON, current_epsilon * EPSILON_DECAY)
    
    if time_in_current_phase_N2 >= target_phase_duration_N2:
        n2_switched = True
        
        # Update Q-table with previous decision
        if state_when_decided_N2 is not None:
            update_Q_value(state_when_decided_N2, chosen_action_N2, 
                          current_reward, current_state, Q_table_N2)
        
        if is_green_phase(current_phase_N2, TLS_J1):
            # Green phase ending: decide next green duration
            chosen_action_N2 = select_duration_action(current_state, Q_table_N2)
            duration_stats_N2[chosen_action_N2] += 1
            state_when_decided_N2 = current_state
            
            # Switch to yellow
            new_phase = switch_traffic_light_phase(TLS_J1)
            phase_start_step_N2 = step
            target_phase_duration_N2 = MIN_YELLOW_DURATION
        else:
            # Yellow phase ending: switch to green with learned duration
            new_phase = switch_traffic_light_phase(TLS_J1)
            phase_start_step_N2 = step
            target_phase_duration_N2 = DURATION_OPTIONS[chosen_action_N2]
    
    # INTERSECTION 2 CONTROL
    time_in_current_phase_N3 = step - phase_start_step_N3
    current_phase_N3 = get_current_phase(TLS_J2)
    
    if time_in_current_phase_N3 >= target_phase_duration_N3:
        n3_switched = True
        
        # Update Q-table with previous decision
        if state_when_decided_N3 is not None:
            update_Q_value(state_when_decided_N3, chosen_action_N3,
                          current_reward, current_state, Q_table_N3)
        
        if is_green_phase(current_phase_N3, TLS_J2):
            # Green phase ending: decide next green duration
            chosen_action_N3 = select_duration_action(current_state, Q_table_N3)
            duration_stats_N3[chosen_action_N3] += 1
            state_when_decided_N3 = current_state
            
            # Switch to yellow
            new_phase = switch_traffic_light_phase(TLS_J2)
            phase_start_step_N3 = step
            target_phase_duration_N3 = MIN_YELLOW_DURATION
        else:
            # Yellow phase ending: switch to green with learned duration
            new_phase = switch_traffic_light_phase(TLS_J2)
            phase_start_step_N3 = step
            target_phase_duration_N3 = DURATION_OPTIONS[chosen_action_N3]
    
    # Determine action taken
    if n2_switched and n3_switched:
        action_taken = 3
    elif n2_switched:
        action_taken = 1
    elif n3_switched:
        action_taken = 2
    
    # Advance simulation
    traci.simulationStep()
    
    # PROGRESS REPORTING (Every 100 steps)
    if step % 100 == 0:
        node2_queue = sum(current_state[0:8])
        node3_queue = sum(current_state[8:16])
        total_queue = node2_queue + node3_queue
        avg_waiting = total_waiting_time / (step + 1)
        
        # Get Q-values for both intersections
        q_vals_n2 = get_Q_values(current_state, Q_table_N2)
        q_vals_n3 = get_Q_values(current_state, Q_table_N3)
        q_vals_str_n2 = "[" + " ".join([f"{q:.2f}" for q in q_vals_n2]) + "]"
        q_vals_str_n3 = "[" + " ".join([f"{q:.2f}" for q in q_vals_n3]) + "]"
        
        # Actions
        action_desc = {
            0: "No Switch",
            1: "Switch N2 Only",
            2: "Switch N3 Only", 
            3: "Switch Both"
        }
        
        print("=" * 80)
        print(f"STEP {step}")
        print("=" * 80)
        print(f"Total Queue:     {total_queue} vehicles (Node2: {node2_queue}, Node3: {node3_queue})")
        print(f"Action Taken:    {action_taken} - {action_desc[action_taken]}")
        print(f"Reward:          {current_reward:.2f}")
        print(f"Cumulative:      {cumulative_reward:.2f}")
        print(f"Avg Waiting:     {avg_waiting:.2f} vehicles/step")
        print(f"Q-values N2:     {q_vals_str_n2}")
        print(f"Q-values N3:     {q_vals_str_n3}")
        print(f"Q-table size:    N2 = {len(Q_table_N2)} | N3 = {len(Q_table_N3)} states")
        
        # Show phase switches with durations
        if n2_switched or n3_switched:
            if n2_switched:
                duration_n2 = get_duration_seconds(chosen_action_N2)
                print(f"  → Node2 switched to phase {get_current_phase(TLS_J1)} (duration: {duration_n2:.1f}s)")
            if n3_switched:
                duration_n3 = get_duration_seconds(chosen_action_N3)
                print(f"  → Node3 switched to phase {get_current_phase(TLS_J2)} (duration: {duration_n3:.1f}s)")
        
        # Store for plotting
        step_history.append(step)
        reward_history.append(cumulative_reward)
        total_queue_history.append(total_queue)
        node2_queue_history.append(node2_queue)
        node3_queue_history.append(node3_queue)
        waiting_time_history.append(avg_waiting)

traci.close()

# RESULTS AND PERFORMANCE ANALYSIS
print("\n" + "="*80)
print(" TRAINING COMPLETED - PERFORMANCE SUMMARY")
print("="*80)
print(f"  Final Cumulative Reward: {cumulative_reward:.2f}")
print(f"  Average Waiting Time: {total_waiting_time/TOTAL_STEPS:.2f} vehicles/step")
print(f"  Q-table Sizes: Node2= {len(Q_table_N2)} | Node3= {len(Q_table_N3)} states")
print("\n" + "-"*80)
print(" DURATION DISTRIBUTION - INTERSECTION 1 (NODE 2):")
print("-"*80)
for i, count in duration_stats_N2.items():
    pct = (count / max(sum(duration_stats_N2.values()), 1)) * 100
    bar = "█" * int(pct / 2)
    print(f"  {get_duration_seconds(i):4.1f}s: {count:5d} times ({pct:5.1f}%) {bar}")

print("\n" + "-"*80)
print(" DURATION DISTRIBUTION - INTERSECTION 2 (NODE 3):")
print("-"*80)
for i, count in duration_stats_N3.items():
    pct = (count / max(sum(duration_stats_N3.values()), 1)) * 100
    bar = "█" * int(pct / 2)
    print(f"  {get_duration_seconds(i):4.1f}s: {count:5d} times ({pct:5.1f}%) {bar}")
print("="*80 + "\n")



