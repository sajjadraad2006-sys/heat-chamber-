# System Identification & Control Synthesis Summary

## 1. FOPDT Step-Response Fit
- $K = 0.0050\,^\circ\text{C}/\text{PWM}$
- $\tau = 500.000\,\text{s}$
- $\theta_{\text{fopdt}} = 30.000\,\text{s}$

## 2. Two-State Thermal Energy-Balance Identification
- $C_h = 100.0000\,\text{J/K}$, $C_a = 400.0000\,\text{J/K}$
- $G_{ha} = 0.0500\,\text{W/K}$, $G_{a0} = 1.0000\,\text{W/K}$
- $\kappa_h = 0.0050\,\text{W/PWM}$, $\kappa_f = 0.00000\,\text{W/(K\cdot PWM)}$
- $\theta = 25.000\,\text{s}$

## 3. Held-Out Validation (40% PWM Step)
- NRMSE: `0.5119`
- $R^2$: `-97.40955`
- RMSE: `1022.7701 °C`

## 4. Synthesized Gains & Observer
- IMC PID: $K_p = 1666.6667$, $K_i = 6.9444$, $K_d = 25000.0000$, $K_b = 0.00417$
- Observability: $\text{rank}(\mathcal{O}) = 3$, $\text{cond}(\mathcal{O}) = 6.795e+09$
- Luenberger gain $L = [-738036.7181, 0.2389, 36974.9026]^T$
- State Feedback: $K_{\text{sf}} = [7040.7997, 4692926.2413]$, $N_{\text{bar}} = 4840983.0347$, $k_d = -141015.9937$
- Residual calibration: $\sigma = 103.1002\,^\circ\text{C}$, $\tau_{\text{res}} = 3.5\sigma = 360.8506\,^\circ\text{C}$
