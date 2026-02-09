import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
import random
from lifelines.datasets import load_waltons
from lifelines import KaplanMeierFitter
def generate_sfn(N):
    G = nx.DiGraph()
    G.add_node(0)
    for i in range(1, N):
        G.add_node(i)
        degrees = [G.in_degree(j) for j in range(i)]
        total_deg = sum(degrees)
        probs = [deg / total_deg if total_deg > 0 else 1 / i for deg in degrees]
        parent = np.random.choice(range(i), p=probs)
        G.add_edge(parent, i)   
        child = np.random.choice(range(i), p=probs)
        G.add_edge(i, child)    
    return G
def cascade_fail(G, states, threshold=0.5):
    changed = True
    while changed:
        changed = False
        for node in G.nodes:
            if not states[node]:
                continue
            providers = list(G.predecessors(node))
            if not providers:
                continue
            alive_frac = np.mean(states[providers])
            if alive_frac < threshold:
                states[node] = 0
                changed = True
    return states
def age_network(G, gamma0=0.0025, gamma1=0.0, d=0.0, eta=0.01):
    N = len(G)
    states = np.ones(N, dtype=int)
    broken = random.sample(range(N), int(d * N))
    for b in broken:
        states[b] = 0

    phi_history = [states.mean()]

    while phi_history[-1] > eta:
        rnd = np.random.rand(N)
        states[(states == 1) & (rnd < gamma0)] = 0
        states[(states == 0) & (rnd < gamma1)] = 1
        states = cascade_fail(G, states)
        phi_history.append(states.mean())

    return np.array(phi_history) 
def ensemble_aging(N, M=100, gamma0=0.0025, gamma1=0.0, d=0.0, eta=0.01):
    phi_list = []
    max_T = 0
    for _ in range(M):
        G = generate_sfn(N)
        phi = age_network(G, gamma0=gamma0, gamma1=gamma1, d=d, eta=eta)
        phi_list.append(phi)
        max_T = max(max_T, len(phi))
    phi_mat = np.zeros((M, max_T))
    for i, phi in enumerate(phi_list):
        phi_mat[i, :len(phi)] = phi
        phi_mat[i, len(phi):] = phi[-1]

    phi_mean = phi_mat.mean(axis=0)
    return phi_mean
def mortality_from_phi(phi_mean):
    eps = 1e-12
    phi_clipped = np.clip(phi_mean, eps, 1.0)
    mu = -np.diff(np.log(phi_clipped))  
    t_mu = np.arange(1, len(phi_mean))
    return t_mu, mu
if __name__ == "__main__":
	from lifelines.datasets import load_waltons
df = load_waltons()
df
from lifelines import KaplanMeierFitter
df137 = df[df["group"] == "control"] 
T = df137["T"].values   
E = df137["E"].values  
kmf = KaplanMeierFitter()
kmf.fit(T, event_observed=E)
t_surv = kmf.survival_function_.index.values      
s_t = kmf.survival_function_["KM_estimate"].values  
eps = 1e-12
s_clip = np.clip(s_t, eps, 1.0)
t_data = t_surv[1:]                       
mu = -(np.log(s_clip[1:]) - np.log(s_clip[:-1]))  
dt = t_surv[1:] - t_surv[:-1]
mu_data = -(np.log(s_clip[1:]) - np.log(s_clip[:-1])) / dt
N = 700
gamma0 = 0.0035
gamma1 = 0.0025
d = 0.04
eta = 0.01
print('hi')
def moving_average(x, w=5):
    return np.convolve(x, np.ones(w)/w, mode='valid')
phi_mean = ensemble_aging(N, M=300, gamma0=gamma0, gamma1=gamma1, d=d, eta=eta)
t_mu, mu_model = mortality_from_phi(phi_mean)
plt.semilogy(t_data, mu_data, 'k.')
label_model = fr"model (N=700, $\gamma_0$=0.0035, $\gamma_1$=0.0025, d=0.04)"
mu_model_smooth = moving_average(mu_model, w=7)
t_mu_smooth = t_mu[3:-3]  
#plt.semilogy(t_mu_smooth, mu_model_smooth, 'r-', label=label_model)
plt.semilogy(t_mu, mu_model, 'r-', label=label_model)
plt.xlabel('t (days)')
plt.ylabel(r'$\mu(t)$')
plt.xlim(0, 80)
plt.title('Drosophila')
plt.legend()
plt.tight_layout()
plt.savefig("mortality_fit_dros_10.png", dpi=300)


