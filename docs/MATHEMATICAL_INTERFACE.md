# From a motion forecast to a bounded cost

Let the control be $a=(\delta_r,\delta_f)$ and let $a_c$ and $W$ denote the current screened box centre and diagonal half-width matrix. For nondegenerate widths define

$$q=W^{-1}(a-a_c)\in[-1,1]^2.$$

The coordinates normalize the two actuators separately. At most nine grid evaluations are available. The interior level on each axis stays away from its endpoints. Shallow water and coastal or recovery conditions can narrow the grid. A valid fit requires six linearly independent screened basis rows.

## Local fit

For $q=(r,f)$ the basis is $(1,r,f,r^2,rf,f^2)$. The least-squares target is the centred forecast score. The extra penalty $0.015(2\beta_5)^2$ acts on pure flap curvature. In v1, the evaluator projects the fitted Hessian onto the positive semidefinite cone, computes the centred fit RMSE after projection and rejects errors greater than 0.02. The constant term is discarded. A common rescaling caps the remaining coefficient vector at $\lVert\beta\rVert_1\leq 0.12$. Nonfinite and flat fits are rejected.

$$b=(\beta_1,\beta_2)^\top,\qquad
H=\begin{pmatrix}2\beta_3&\beta_4\\\beta_4&2\beta_5\end{pmatrix}\succeq 0.$$

$$J_j(a)=J_{\rm phys}(a)+j\,\ell(q),\qquad
\ell(q)=b^\top q+\tfrac12 q^\top Hq,\qquad j\in\{0,1\}.$$

The coefficients, centre and widths are fixed for the duration of a solve. The added gradient and Hessian in actuator coordinates are $j W^{-\top}(b+Hq)$ and $j W^{-\top}H W^{-1}$. The solver differentiates the polynomial and the physical rollout. It never differentiates through the network.

## Interpreting the limit

Each basis monomial has magnitude at most one on this box. The triangle inequality gives

$$|\ell(q)|\leq 0.12,\qquad |\ell(q)-\ell(q')|\leq 0.24.$$

A strict reversal between two physical costs therefore requires a physical gap below 0.24, assuming the same box and state before trim. A smaller gap makes reversal possible, without implying it happens or improves the outcome. The bound applies to each comparison at one decision. It does not bound later trajectory separation or make the full NMPC problem convex.

On the archived weak-wind Costiera case at 75 s, changing the command increased physical cost by 0.000997 and lowered the correction by 0.001993. The combined cost fell by 0.000996. Subsequent control decisions also contributed to the eventual arrival.

## Verification

The [v1 fitting function](../world/sail_jepa_nmpc_revised.py) and [solver interface](../world/sail_jepa_nmpc_kernel_grid_first.py) implement this calculation. The [factorial](../scripts/benchmark_sail_jepa_factorial.py) passes zero coefficients after the checks to isolate the contribution of the learned term. Both learned refits disable dispersion. The [amplitude diagnostic](../scripts/sail_peer_sensitivity.py) equalizes score ranges on jointly accepted fits after the simulations. It does not change any executed command.
