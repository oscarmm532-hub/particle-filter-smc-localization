# Particle Filter (SMC): 2D Range-Only Robot Localization

A from-scratch **Sequential Monte Carlo (Bootstrap) Particle Filter** workstation built with **Python**, **NumPy**, **Pandas**, **Matplotlib**, and **Streamlit** for global 2D robot localization from noisy range-only beacons, featuring **adaptive systematic resampling**, **$N_{\text{eff}}$ degeneracy monitoring**, and **kidnapped robot recovery**.

🚀 **Live Demo:** [Try the Particle Filter (SMC) Lab Here](https://oscar-particle-filter-smc.streamlit.app/)

## Modular Particle Filter Architecture
```mermaid
flowchart LR
    A["Global Uniform Init<br/>N Particles Over 2D Arena"] --> B["Motion Propagation<br/>Odometry Control + Noise"]
    B --> C["Likelihood Weighting<br/>Range-Only Beacon Residuals"]
    C --> D["Effective Sample Size<br/>N_eff = 1 / Σ wᵢ²"]
    D --> E{"N_eff < τ·N?"}
    E -->|Yes| F["Systematic Resampling<br/>O(N) + Roughening Jitter"]
    E -->|No| G["Weighted Pose Estimate<br/>Mean • Spread • RMSE"]
    F --> G
```

## Project Structure
* `src/particle_filter.py` — Implements the **Bootstrap SMC** engine with $O(N)$ low-variance **systematic resampling**, log-domain weight stabilization, **effective sample size ($N_{\text{eff}}$)** tracking, adaptive roughening jitter, and keyframe snapshots.
* `src/robot_sim.py` — Simulates a curved 2D trajectory across four fixed range-only beacons with configurable odometry/sensor noise and an optional **kidnapped robot** teleportation event, computing Euclidean localization error and global **RMSE**.
* `app.py` — Interactive Streamlit workstation with controls for particle count ($N$), trajectory length ($T$), odometry noise ($\sigma_u$), beacon noise ($\sigma_z$), resampling threshold ($N_{\text{eff}}/N$), and kidnapped robot toggle, plotting the final particle cloud, error curve, $N_{\text{eff}}$ history, and snapshot summary table.
* `requirements.txt` — Project dependencies.

## Key Technical Highlights
* **Global Non-Gaussian Localization:** Initializes particles uniformly across the entire arena to localize the robot without any prior starting pose.
* **Adaptive Degeneracy Control:** Tracks $N_{\text{eff}}$ at every timestep and triggers low-variance systematic resampling plus roughening jitter only when weight concentration crosses the user-defined threshold.
* **Multimodal Recovery Testing:** Includes a toggleable kidnapped robot jump to evaluate how quickly the particle cloud re-converges to the true pose using range-only measurements.
<img width="927" height="392" alt="image" src="https://github.com/user-attachments/assets/d2d7aafa-0815-4cd8-bd19-ae8e77d5ea68" />
