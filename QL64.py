import os
import sys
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
    '-c', 'test4.sumocfg',
    '--step-length', '0.10',
    '--delay', '1000',
    '--lateral-resolution', '0'
]

# connection between SUMO and Traci
traci.start(Sumo_config)
traci.gui.setSchema("View #0", "real world")


#DEFINE VARIABLES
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

# Current phases 
current_phase_N2 = 0
current_phase_N3 = 0

# Simulation Parameters
TOTAL_STEPS = 10000


#FUNCTIONS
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

def get_state():
    """
    Get current state from BOTH intersections
    State includes: queue lengths (16 values) + current phases (2 values)
    """
    global q_N2_EB_0, q_N2_EB_1, q_N2_SB_0, q_N2_SB_1
    global q_N2_WB_0, q_N2_WB_1, q_N2_NB_0, q_N2_NB_1
    global q_N3_EB_0, q_N3_EB_1, q_N3_SB_0, q_N3_SB_1
    global q_N3_WB_0, q_N3_WB_1, q_N3_NB_0, q_N3_NB_1
    global current_phase_N2, current_phase_N3
    
    # NODE 2 DETECTORS (Intersection 1)
    q_N2_EB_0 = get_queue_length("Node12R0")
    q_N2_EB_1 = get_queue_length("Node12R1")
    q_N2_SB_0 = get_queue_length("Node27U1")
    q_N2_SB_1 = get_queue_length("Node27U2")
    q_N2_WB_0 = get_queue_length("Node23L1")
    q_N2_WB_1 = get_queue_length("Node23L2")
    q_N2_NB_0 = get_queue_length("Node25D0")
    q_N2_NB_1 = get_queue_length("Node25D1")
    
    # NODE 3 DETECTORS (Intersection 2)
    q_N3_EB_0 = get_queue_length("Node23R0")
    q_N3_EB_1 = get_queue_length("Node23R1")
    q_N3_SB_0 = get_queue_length("Node38U1")
    q_N3_SB_1 = get_queue_length("Node38U2")
    q_N3_WB_0 = get_queue_length("Node34L1")
    q_N3_WB_1 = get_queue_length("Node34L2")
    q_N3_NB_0 = get_queue_length("Node36D0")
    q_N3_NB_1 = get_queue_length("Node36D1")
    
    # Get current phases
    current_phase_N2 = get_current_phase("J1")
    current_phase_N3 = get_current_phase("J2")
    
    return (
        q_N2_EB_0, q_N2_EB_1, q_N2_SB_0, q_N2_SB_1,
        q_N2_WB_0, q_N2_WB_1, q_N2_NB_0, q_N2_NB_1,
        q_N3_EB_0, q_N3_EB_1, q_N3_SB_0, q_N3_SB_1,
        q_N3_WB_0, q_N3_WB_1, q_N3_NB_0, q_N3_NB_1,
        current_phase_N2, current_phase_N3
    )


#SIMULATION
# Lists to record data for plotting
step_history = []
reward_history = []
total_queue_history = []
node2_queue_history = []
node3_queue_history = []
waiting_time_history = []
cumulative_reward = 0.0
total_waiting_time = 0.0

print("\n" + "="*70)
print("  INTERSECTION MONITORING - Node2 + Node3")
print("  State Space: 16 queue detectors + 2 phase indicators = 18 dimensions")
print("="*70 + "\n")

for step in range(TOTAL_STEPS):
    current_simulation_step = step
    
    # 1. Observe current state
    state = get_state()
    
    # Store previous phases for comparison
    prev_phase_N2 = state[16]
    prev_phase_N3 = state[17]
    
    # 2. Advance simulation (no action taken - using default traffic light logic)
    traci.simulationStep()
    
    # 3. Observe new state
    new_state = get_state()
    
    # 4. Calculate reward
    reward = get_reward(new_state)
    cumulative_reward += reward
    
    # Track waiting time (proxy for fuel efficiency)
    current_waiting = sum(new_state[:-2])
    total_waiting_time += current_waiting
    
    # Detect phase changes
    phase_changed_n2 = (new_state[16] != prev_phase_N2)
    phase_changed_n3 = (new_state[17] != prev_phase_N3)
    
    # Print progress every 100 steps
    if step % 100 == 0:
        node2_queue = sum(new_state[0:8])
        node3_queue = sum(new_state[8:16])
        total_queue = node2_queue + node3_queue
        avg_waiting = total_waiting_time / (step + 1)
        
        print(f"\n{'='*70}")
        print(f"STEP {step}")
        print(f"{'='*70}")
        print(f"  Total Queue:     {total_queue} vehicles (Node2: {node2_queue}, Node3: {node3_queue})")
        print(f"  Current Phases:  Node2 = Phase {new_state[16]} | Node3 =  Phase {new_state[17]}")
        print(f"  Reward:          {reward:.2f}")
        print(f"  Cumulative:      {cumulative_reward:.2f}")
        print(f"  Avg Waiting:     {avg_waiting:.2f} vehicles/step")
        
        # Record for plotting
        step_history.append(step)
        reward_history.append(cumulative_reward)
        total_queue_history.append(total_queue)
        node2_queue_history.append(node2_queue)
        node3_queue_history.append(node3_queue)
        waiting_time_history.append(avg_waiting)
    
    # Print phase changes as they happen
    if phase_changed_n2:
        print(f"  Node2 switched: Phase {prev_phase_N2} → Phase {new_state[16]}")
    if phase_changed_n3:
        print(f"  Node3 switched: Phase {prev_phase_N3} → Phase {new_state[17]}")

# close connection
traci.close()

print("\n" + "="*70)
print(" SIMULATION COMPLETED!")
print(f"  Final Cumulative Reward: {cumulative_reward:.2f}")
print(f"  Average Waiting Time: {total_waiting_time/TOTAL_STEPS:.2f} vehicles/step")
print("="*70 + "\n")


