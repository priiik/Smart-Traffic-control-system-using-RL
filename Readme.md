# 🚦 Smart Traffic Signal Control System
**An Intelligent Multi-Agent Q-Learning Based Traffic Signal Controller**  
*Using SUMO, Python, TraCI, and Reinforcement Learning*


## 📌 Overview
Urban traffic congestion leads to long travel times, higher fuel consumption, and increased pollution. Traditional fixed-time traffic signals cannot adapt to real-time traffic variations.

This project implements a **Smart Traffic Signal Control System** using **Multi-Agent Q-Learning**, capable of dynamically adjusting green-light durations at **multiple intersections** to minimize waiting time, reduce congestion, and improve traffic flow.

The system is trained and evaluated using **SUMO**, real-world road networks from **OpenStreetMap**, and a custom RL environment.


## ✨ Key Features
- 🧠 **Multi-Agent Q-Learning** for independent intersection control  
- 🚗 **Real-time queue length detection** via lane-area detectors  
- 🔄 **Dynamic green duration control** (2–10 seconds)  
- 🌍 **Tested on real-world networks**: Jinan (China) & New York City  
- 📉 Reductions in:
  - Waiting time  
  - Queue length  
  - Time loss  
  - CO₂ emissions  
- 📈 Improved overall vehicle speed and throughput  


## 🎯 Objectives
1. Minimize average vehicle waiting time  
2. Reduce congestion across intersections  
3. Dynamically optimize red, yellow, and green durations  
4. Improve fuel efficiency through smoother flows  
5. Enable scalable multi-intersection coordination  


## 🧩 System Architecture

### **State Space (18 Dimensions)**
- 16 queue length detector values  
- 2 active signal phase indicators  
- Queue discretization:
  - 0 vehicles → 0  
  - 1–5 vehicles → 1  
  - 6+ vehicles → 2  

### **Action Space**
Green duration options:
[2s, 4s, 6s, 8s, 10s]

Yellow duration fixed at 2 seconds.

### **Reward Function Components**
- **Waiting Time Penalty**
- **Congestion Penalty** (non-linear)
- **Load Balancing Penalty**
- **Efficiency Bonuses** for cleared or lightly loaded lanes

### **Q-Learning Update Rule**
Q(s,a) ← Q(s,a) + α [ r + γ·maxQ(s’,a’) − Q(s,a) ]


**Parameters**
- α = 0.15  
- γ = 0.95  
- ε decays from 0.40 → 0.10  


## 🛠 Tech Stack
- **Python**  
- **SUMO (Simulation of Urban Mobility)**  
- **TraCI** (SUMO-Python bridge)  
- **OpenStreetMap** for road networks  
- Libraries: `numpy`, `pandas`, `matplotlib`  


## 📥 Implementation Previews
- SUMO simulation of 3-lane, multi-intersection network  
- Q-Learning console logs with:
  - state transitions  
  - actions  
  - Q-table updates  
  - reward calculations  
- Real-world dataset integration:
  - Jinan, China  
  - New York City  



## 📊 Results

### **Performance Improvements (Q-Learning vs Fixed Duration)**
| Metric | Improvement |
|--------|-------------|
| Waiting Time | **↓ 77%** |
| Queue Length | **↓ 78%** |
| Time Loss | **↓ 73%** |
| CO₂ Emissions | **↓ 21%** |
| Average Speed | **↑ 137%** |

The RL controller significantly outperformed traditional fixed-timing systems across all metrics.


## ✅ Summary of Work Completed
- Built a multi-agent RL system for multi-intersection control  
- Designed 18-dimensional state representation  
- Created dynamic green-duration actions  
- Developed custom reward function  
- Trained agents for 10,000+ simulation steps  
- Evaluated using queue length, waiting time, emissions, time loss  
- Tested on synthetic & real-world networks (Jinan & NYC)  


## ⚠️ Limitations
- Action space limited to 2–10 seconds  
- Q-Learning struggles with scalability in very large networks  
- Only queue detectors used (no speed/density data)  
- SUMO cannot fully model real-world randomness (accidents, weather)  


## 🚀 Future Scope
- Integrate with IoT & GPS-based systems  
- Emergency vehicle prioritization  
- Scale to large city-wide corridor networks  
- Explore Deep RL (DQN, PPO, Graph Neural RL)  
- Use richer traffic features (speed, density, turning ratios)  


## 📝 Conclusion
The Smart Traffic Signal Control System effectively reduces congestion, minimizes waiting time, and improves overall traffic efficiency. Using adaptive Q-Learning-based control, it demonstrates a scalable and sustainable approach to modern urban traffic management.



