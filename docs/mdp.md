# Mathematical formulation

## Common framework

Each instance defines an episodic MDP (S, A, P, R, γ). An episode is a constructive optimization process. The instance is generated randomly at reset; transitions after reset are deterministic. The feasible-action set A(s) is computed from the exact combinatorial constraints. Rewards decompose the raw objective (up to a fixed scaling factor), so undiscounted return (γ = 1) is aligned with the objective. Internal states track partial solutions and their cumulative objectives; action tokens omit accumulated costs where they do not influence future transitions or incremental rewards.

## 1. Traveling Salesman Problem

Given positions p₀, ..., pₙ₋₁ in [0,1]², minimize

$$\min_{\sigma}\sum_{t=0}^{n-1}\|p_{\sigma_t}-p_{\sigma_{(t+1)\bmod n}}\|_2,\quad \sigma_0=0.$$

- State: coordinates, visited set, current city, starting city, accumulated distance.
- Action: select any unvisited city.
- Transition: append selected city and mark it visited. At completion append the starting city automatically.
- Reward: negative edge distance; the final step includes the return edge.
- Policy tokens: city/current/start coordinates, current-city and starting-city distances, visited flag and progress.

A route is a valid Hamiltonian cycle after n−1 decisions.

## 2. Capacitated Vehicle Routing

Given customer demands qᵢ, depot 0, and vehicle capacity Q, find depot-to-depot trips covering every customer exactly once and satisfying Σqᵢ ≤ Q on every trip. Minimize summed Euclidean travel distance.

- State: depot/customer coordinates, demands, served set, current location, remaining capacity, accumulated distance.
- Action: visit an unserved customer with demand no larger than remaining capacity, or return to depot when away from it.
- Transition: visiting a customer consumes its demand; depot replenishes capacity. Final customer automatically closes the last trip.
- Reward: negative traveled distance, including the final return.
- Policy tokens: location/current/depot coordinates, distances, normalized demands and load, depot and served indicators.

Unlimited identical trips are allowed; there is no fleet-count constraint. Empty depot-to-depot trips cannot occur. Since each departure must serve a new customer before the next depot return, the episode has finite length.

## 3. Binary Knapsack

Given values vᵢ, weights wᵢ and capacity C,

$$\max_{x\in\{0,1\}^n}\sum_i v_i x_i \quad\text{subject to}\quad\sum_i w_i x_i\le C.$$

- State: weights, values, selected set, remaining capacity, accumulated value.
- Action: select a not-yet-selected item that fits or explicitly stop.
- Transition: deduct selected weight and add value; stop or terminate automatically when no item fits.
- Reward: selected item value divided by 100, zero for stop.
- Policy tokens: weights, values, fit relative to initial capacity, selected flag, remaining capacity and stop indicator.

The exact reference uses D[c] = max(D[c], D[c−wᵢ] + vᵢ) with capacities iterated in reverse for each item.

## 4. Job-Shop Scheduling

Each job j is a chain of n operations, with fixed duration dⱼₖ and required machine mⱼₖ. No overlapping operations on the same machine and no overlap or out-of-order execution within a job are permitted. Minimize the maximum operation completion time Cmax.

- State: all durations and machine assignments, next operation per job, job-ready and machine-ready times, partial schedule, current makespan.
- Action: dispatch the next unscheduled operation of any unfinished job.
- Transition: start time = max(job-ready, machine-ready); both clocks advance to completion. The next operation in the selected job becomes eligible.
- Reward: negative incremental makespan divided by 19n.
- Policy tokens: operation/job/machine identifiers, duration, predecessor completion status, resource-ready times, earliest start, remaining work and makespan.

The reward telescopes to −Cmax/(19n). The constructive decoder appends operations to machine timelines; it does not insert operations into idle gaps. This is a standard feasible dispatch formulation, but restricts how a partial schedule may be extended.

## Shared policy, independent training

For each problem p, its policy πθ,p gets problem-specific token features (padded to 12 dimensions), the legal-action set, and independently optimized parameters. The network is an attention encoder without positional embeddings: permuting equivalent candidate tokens permutes the corresponding scores. Job and machine identity are explicit features.

The actor uses a pooled context g and contextualized candidate embeddings hᵢ with learned projections:

$$z_i = 10\tanh\left(\frac{(W_q g)^\top W_k h_i}{\sqrt{d}}\right),\quad
\pi_\theta(i|s)=\frac{\exp z_i}{\sum_{j\in A(s)}\exp z_j},\ i\in A(s).$$

Infeasible action logits are −∞ before normalization. The critic predicts Vφ(s) from g. Actor and critic share the encoder but have separate heads.

For one complete trajectory, GAE uses δₜ = rₜ + γ V(sₜ₊₁) − V(sₜ), with terminal V = 0, and

$$\hat A_t=\sum_{l=0}^{T-t-1}(\gamma\lambda)^l\delta_{t+l}.$$

The clipped PPO surrogate maximizes

$$\mathbb E_t\left[\min\left(\rho_t\hat A_t,
\operatorname{clip}(\rho_t,1-\epsilon,1+\epsilon)\hat A_t\right)\right],\quad
\rho_t=\frac{\pi_\theta(a_t|s_t)}{\pi_{\theta_{old}}(a_t|s_t)}.$$

Training minimizes its negative plus a Huber value loss and negative entropy regularization. Samples from complete rollout episodes are shuffled into minibatches with normalized advantages. The model logs mean episode objective, loss, and approximate KL divergence.

## Evaluation methodology

Use exactly the same held-out instance seeds for all policies. The evaluator reports the mean and standard deviation of each method and the mean of per-instance relative objective differences (positive means worse than its reference). For knapsack the reference is exact DP; for routing and scheduling it is a heuristic, not a provable optimum. Use independently trained seeds and external benchmark adapters before making comparisons with published methods. Synthetic results must not be presented as standard benchmark scores.

Complexity: attention is quadratic in the number of tokens; JSSP has n² tokens, giving O(n⁴) attention time/memory in n. CVRP and knapsack have an additional depot/stop token. Models support variable token counts at inference, although generalization to unseen sizes is not established.
