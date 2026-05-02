##Importing libraries 

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
import os

os.makedirs("figures", exist_ok=True)

##Global Style 
plt.rcParams.update({
    "font.family": "serif",
    # "font.family": "sans-serif",
    
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.titlesize": 13,
    "axes.labelsize": 11,
    # "xtick.labelsize": 10,
    "xtick.labelsize": 9,
    
    "ytick.labelsize": 9,"figure.dpi": 150,
})

SEED=2512 ##set a random seed for reproducibility
rng=np.random.default_rng(SEED)

##Exxperiment 1 

print("Running Experiment 1\n")
def run_td_learning(n_trials, alpha, gamma, cs_step, reward_step, n_steps,
                    reward_prob=1.0, rng=rng):

    V=np.zeros(n_steps + 1) ##value funciton over varioud time step 
    deltas=np.zeros((n_trials,n_steps))

    for trial in range(n_trials):
        r=np.zeros(n_steps)
        if rng.random() < reward_prob:
            r[reward_step]=1.0 ##reward delivered     

        d=np.zeros(n_steps)
        for t in range(n_steps):
            d[t]=r[t] + gamma * V[t + 1] - V[t]
            V[t]+= alpha * d[t]
        deltas[trial]=d

    return V, deltas


##hyperparameters for TD learning simulation


N_STEPS,CS_STEP,REWARD_STEP,N_TRIALS,ALPHA,GAMMA =20,5,15,800,0.08,0.95


##1st phase , no learning yet 
_, deltas_naive=run_td_learning(50, ALPHA, GAMMA, CS_STEP, REWARD_STEP, N_STEPS)

##phase 2nd, after  learning 
_, deltas_trained = run_td_learning(N_TRIALS, ALPHA, GAMMA, CS_STEP, REWARD_STEP, N_STEPS)


##phase 3rd , reward expected but absent 
_, deltas_omit = run_td_learning(N_TRIALS, ALPHA, GAMMA, CS_STEP, REWARD_STEP,
                                  N_STEPS, reward_prob=0.0)


# We want the 1st omission trial after full learning, so train first then omit
V_trained, _ = run_td_learning(N_TRIALS, ALPHA, GAMMA, CS_STEP, REWARD_STEP,
                                N_STEPS)


##simulate the single emission trial using learned V 

omit_r= np.zeros(N_STEPS) ##reward never comes 
d_omit   =np.zeros(N_STEPS)
V_tmp=V_trained.copy()
for t in range(N_STEPS):
    d_omit[t] = omit_r[t] + GAMMA * V_tmp[t + 1] - V_tmp[t]

timesteps=np.arange(N_STEPS)

fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=False)
fig.suptitle(
    "Experiment 1 -- TD Signal Replicates Dopamine Neuron Firing (Schultz et al.., 1997)",
    fontsize=12, fontweight="bold", y=1.02
)

subtitles = ["A.  Before Learning\n(naive agent, trial 1-50)","B.  After Learning\n(trained agent, trial 800)","C.  Reward Omission\n(trained agent, reward withheld)",
]
data_to_plot = [
    deltas_naive[-1],
    deltas_trained[-1],
    d_omit,
]
# colors = ["#4878CF", "#4878DF", "#CF4848"]
colors = ["#4878CF", "#4878CF", "#CF4848"]


for ax, title, delta, color in zip(axes, subtitles, data_to_plot, colors):
    ax.bar(timesteps, delta, color=color, alpha=0.75, width=0.8)
    ax.axhline(0, color="black", lw=0.8, ls="--")
    ax.axvline(CS_STEP,     color="green",  lw=1.5, ls=":", label="CS (cue)")
    ax.axvline(REWARD_STEP, color="orange", lw=1.5, ls=":", label="US (reward)")
    ax.set_xlabel("Timestep within trial")
    ax.set_ylabel("TD Error  δ(t)")
    ax.set_title(title, fontsize=10)
    ax.legend(fontsize=8, loc="upper left")
    ax.set_xlim(-0.5, N_STEPS - 0.5)

plt.tight_layout()
plt.savefig("figures/exp1_dopamine_td.png", bbox_inches="tight")
plt.close()
print("-->figures/exp1_dopamine_td.png saved.")


##Experiment 2 

print("Running Experiment 2\n")
class QLearningAgent:

    def __init__(self, alpha=0.1, gamma=0.95, temp=0.5):
        self.alpha = alpha
        self.gamma = gamma
        self.temp  = temp
        self.Q     = np.zeros((2, 5, 5, 2))

    def choose(self, state, rng):
        q = self.Q[state]
        logits = q / self.temp ##softmax 
        logits -= logits.max()
        probs = np.exp(logits) / np.exp(logits).sum()
        return rng.choice(2, p=probs)

    def update(self, state, action, reward, next_state, cocaine_on=False):
        td_error = reward + self.gamma * self.Q[next_state].max() - self.Q[state][action]
        if cocaine_on:
            td_error = max(td_error, 0.0)
        self.Q[state][action] += self.alpha * td_error
        return td_error

def run_addiction_experiment(n_episodes, cocaine_phase_start, cost_levels,
                              baseline_alt_reward=0.8, rng=rng):

    agent = QLearningAgent()
    drug_prefs = []
    cost_sens  = {c: [] for c in cost_levels}

    for ep in range(n_episodes):
        cocaine_on = ep >= cocaine_phase_start
        cost       = cost_levels[ep % len(cost_levels)]
        drug_avail = 1
        satiation  = 2

        drug_reward = max(0, 1.5 - 0.2 * cost) if not cocaine_on else 1.5 ##drug reward 

        state =(drug_avail, cost, satiation)
        action     = agent.choose(state, rng)
        next_state = (drug_avail, min(cost + 1, 4), min(satiation + 1, 4))

        reward = drug_reward if action == 0 else baseline_alt_reward
        agent.update(state, action, reward, next_state, cocaine_on=cocaine_on)

        drug_prefs.append(action == 0)
        for c in cost_levels:
            s = (1, c, 2)
            q = agent.Q[s]
            logits = q / agent.temp
            logits -= logits.max()
            p = np.exp(logits) / np.exp(logits).sum()
            cost_sens[c].append(p[0]) ##take drug 

    return drug_prefs, cost_sens

N_EP        = 2000 ##espideos 
COKE_START  = 800 ##Start 
COST_LEVELS = [0, 1, 2, 3, 4] ##Levels of cost

prefs_normal, csens_normal = run_addiction_experiment(
    N_EP, cocaine_phase_start=N_EP + 1,  
    cost_levels=COST_LEVELS
)
prefs_coke, csens_coke = run_addiction_experiment(
    N_EP, cocaine_phase_start=COKE_START,
    cost_levels=COST_LEVELS
)


##Here use convolve to smoothen the curve 

def smooth(arr, w=60):
    return np.convolve(arr, np.ones(w) / w, mode="valid")

fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
fig.suptitle(
    "Experiment 2 — Cocaine Disrupts TD Signal: Reward & Cost Insensitivity",
    fontsize=12, fontweight="bold", y=1.02
)

##Panel A
ax = axes[0]
ax.plot(smooth(prefs_normal), color="#4878CF", lw=1.8, label="Normal agent")
ax.plot(smooth(prefs_coke),   color="#CF4848", lw=1.8, label="Cocaine agent")
ax.axvline(COKE_START - 30, color="red", lw=1.2, ls="--", label="Cocaine onset")
ax.set_xlabel("Episode")
ax.set_ylabel("P(take drug)")
ax.set_title("A. Change in Drug preference over time")
ax.legend(fontsize=9)
ax.set_ylim(0, 1.05)


##panel B 
ax = axes[1]
final_slice = slice(-200, None)
normal_cost_curve = [np.mean(csens_normal[c][final_slice]) for c in COST_LEVELS]
coke_cost_curve   = [np.mean(csens_coke[c][final_slice])   for c in COST_LEVELS]
ax.plot(COST_LEVELS, normal_cost_curve, "o-", color="#4878CF", lw=2, label="Normal agent")
ax.plot(COST_LEVELS, coke_cost_curve,   "s-", color="#CF4848", lw=2, label="Cocaine agent")
ax.set_xlabel("Cost level")
ax.set_ylabel("P(take drug)")
ax.set_title("B.  Cost Insensitivity\n(cocaine agent ignores cost)")
ax.legend(fontsize=9)
ax.set_ylim(0, 1.05)
ax.set_xticks(COST_LEVELS)


##Panel C
ax = axes[2]
# Simulate TD errors for 500 steps in normal vs cocaine conditions
V_n = np.zeros(21); V_c = np.zeros(21)
td_normal = []; td_coke = []
for _ in range(500):
    t     = rng.integers(0, N_STEPS)
    r     = rng.random()
    td_n  = r + GAMMA * V_n[t + 1] - V_n[t]
    td_c  = max(0, r + GAMMA * V_c[t + 1] - V_c[t])  # cocaine clamps
    V_n[t] += ALPHA * td_n
    V_c[t] += ALPHA * td_c
    td_normal.append(td_n)
    td_coke.append(td_c)

bins = np.linspace(-1.2, 1.2, 35)
ax.hist(td_normal, bins=bins, alpha=0.65, color="#4878CF", label="Normal δ", density=True)
ax.hist(td_coke,   bins=bins, alpha=0.65, color="#CF4848", label="Cocaine δ (clamped)", density=True)
ax.axvline(0, color="black", lw=1, ls="--")
ax.set_xlabel("TD Error  δ")
ax.set_ylabel("Density")
ax.set_title("C.  TD Error Distribution\n(cocaine eliminates negative δ)")
ax.legend(fontsize=9)

plt.tight_layout()
plt.savefig("figures/exp2_addiction.png", bbox_inches="tight")
plt.close()
print("  ---> figures/exp2_addiction.png saved.")




##Experiment 3 


print("\nRunning Experiment 3\n")
def run_daw_task(n_trials, w_mb, alpha_mf=0.3, alpha_mb=0.3,
                 gamma=0.95, beta=5.0, p_common=0.7, rng=rng):
    r_probs = rng.uniform(0.25, 0.75, (2, 2)) ##reward probabilities

    Q1_mf = np.zeros(2)
    Q2_mf = np.zeros((2, 2))

    T = np.array([[p_common, 1 - p_common],   
                  [1 - p_common, p_common]])   ##MB transitions 

    results = []
    prev_a1 = 0

    for _ in range(n_trials):
        Q1_mb = np.array([ ##stage 1 
            T[a1] @ [Q2_mf[s2].max() for s2 in range(2)]
            for a1 in range(2)
        ])
        # Q1_hb=(1-w_mb) * Q1_mf + w_mb
        Q1_hb = (1 - w_mb) * Q1_mf + w_mb * Q1_mb


        logits = beta * Q1_hb ##softmax choice , now corrected 
        # logits = logits.max()
        logits -= logits.max()
        
        p1=np.exp(logits) / np.exp(logits).sum()
        a1=rng.choice(2, p=p1)

        common=rng.random()<p_common ##transitions 
        if common:
            s2=a1 ##common outcome 
        else:
            s2=1-a1 ##rare out come 

        logits2 = beta * Q2_mf[s2]
        # logits2 = logits2.max() ##stage 2 
        logits2 -= logits2.max() ##stage 2 

        p2=np.exp(logits2) / np.exp(logits2).sum()
        a2=rng.choice(2, p=p2)

        rewarded = rng.random() < r_probs[s2, a2]
        r = float(rewarded) ##reward 

        td2 = r - Q2_mf[s2, a2]
        Q2_mf[s2, a2] += alpha_mf * td2
        td1 = Q2_mf[s2].max() - Q1_mf[a1]
        Q1_mf[a1] += alpha_mf * td1
        # Q1_mb=alpha_mf * gamma
        Q1_mf[a1] += alpha_mf * gamma * td2 ##rewrd credit to stage 2 

        stayed = int(a1 == prev_a1)
        results.append((int(rewarded), int(common), stayed))
        prev_a1 = a1

        # Slow random walk of reward probs
        r_probs += rng.normal(0, 0.025, (2, 2))
        r_probs = np.clip(r_probs, 0.1, 0.9)

    return np.array(results)

N_TRIALS_DAW = 200
N_SUBJECTS   = 60

def stay_probs(results):
    probs = {}
    for rew in [0, 1]:
        for com in [0, 1]:
            mask = (results[:, 0] == rew) & (results[:, 1] == com)
            if mask.sum() > 0:
                probs[(rew, com)] = results[mask, 2].mean()
            else:
                probs[(rew, com)] = np.nan
    return probs

# Simulate three types of agents
configs = {
    "Pure Model-Free\n(w_mb=0.0)":   0.0,
    "Mixed Agent\n(w_mb=0.5)":       0.5,
    "Pure Model-Based\n(w_mb=1.0)":  1.0,
}

fig, axes = plt.subplots(1, 3, figsize=(13, 4.5), sharey=True)
fig.suptitle(
    "Experiment 3 — Daw Task: Stay Probabilities Reveal Model-Free vs Model-Based Strategies",
    fontsize=12, fontweight="bold", y=1.02
)

bar_w   = 0.32
x       = np.array([0, 1])
c_color = "#4878CF"
r_color = "#CF4848"

for ax, (label, w_mb) in zip(axes, configs.items()):
    # Aggregate over subjects
    all_sp = {k: [] for k in [(0,0),(0,1),(1,0),(1,1)]}
    for _ in range(N_SUBJECTS):
        res = run_daw_task(N_TRIALS_DAW, w_mb=w_mb, rng=rng)
        sp  = stay_probs(res)
        for k, v in sp.items():
            if not np.isnan(v):
                all_sp[k].append(v)

    common_rew    = np.mean(all_sp[(1, 1)])
    common_norew  = np.mean(all_sp[(0, 1)])
    rare_rew      = np.mean(all_sp[(1, 0)])
    rare_norew    = np.mean(all_sp[(0, 0)])

    common_err    = np.std(all_sp[(1, 1)]) / np.sqrt(N_SUBJECTS)
    common_noerr  = np.std(all_sp[(0, 1)]) / np.sqrt(N_SUBJECTS)
    rare_err      = np.std(all_sp[(1, 0)]) / np.sqrt(N_SUBJECTS)
    rare_noerr    = np.std(all_sp[(0, 0)]) / np.sqrt(N_SUBJECTS)

    ax.bar(x - bar_w/2, [common_rew, rare_rew],    bar_w, color=c_color,
           alpha=0.8, label="Rewarded",   yerr=[common_err, rare_err],    capsize=4)
    ax.bar(x + bar_w/2, [common_norew, rare_norew], bar_w, color=r_color,
           alpha=0.8, label="Unrewarded", yerr=[common_noerr, rare_noerr], capsize=4)

    ax.set_xticks(x)
    ax.set_xticklabels(["Common\ntransition", "Rare\ntransition"])
    ax.set_ylabel("P(stay)" if ax == axes[0] else "")
    ax.set_title(label, fontsize=10)
    ax.set_ylim(0.3, 0.95)
    ax.legend(fontsize=8)

plt.tight_layout()
plt.savefig("figures/exp3_daw_task.png", bbox_inches="tight")
plt.close()
print(" --> figures/exp3_daw_task.png saved.")


##Experiment 4 

print("\nRunning Experiment 4\n")
def effective_mb_weight(n_reps, n_examples, decay_rate=0.004):

    repetition_ratio = n_reps / max(n_examples, 1)
    w_model_based=np.exp(-decay_rate * repetition_ratio * n_reps)
    return np.clip(w_model_based, 0.0, 1.0)

reps = np.arange(1, 2001)

# Small training set (repetitive, like habit formation)
w_small  = np.array([effective_mb_weight(r, n_examples=10,  decay_rate=0.005) for r in reps])
# Medium training set
w_medium = np.array([effective_mb_weight(r, n_examples=50,  decay_rate=0.003) for r in reps])
# Large training set (diverse, favors model-based)
w_large  = np.array([effective_mb_weight(r, n_examples=200, decay_rate=0.001) for r in reps])


def devaluation_performance(w_mb_arr, rng=rng):
    
        # n_trials = 100

    return w_mb_arr  # perfect MB = 1.0, pure MF = 0.0

perf_small  = devaluation_performance(w_small)
perf_medium = devaluation_performance(w_medium)
perf_large  = devaluation_performance(w_large)


## Here I am also showing the stay probability interaction that is reward and transitions as w_model_based is changing .
w_vals  = np.linspace(0, 1, 20)
interaction_scores = []
for w in w_vals:
    all_int = []
    for _ in range(30):
        res = run_daw_task(150, w_mb=w, rng=rng)
        sp  = stay_probs(res)
        com_diff  = sp.get((1,1), 0.5) - sp.get((0,1), 0.5)
        rare_diff = sp.get((1,0), 0.5) - sp.get((0,0), 0.5)
        all_int.append(com_diff - rare_diff)
    interaction_scores.append(np.mean(all_int))
interaction_scores = np.array(interaction_scores)

fig = plt.figure(figsize=(13, 6.5))
gs  = GridSpec(1, 2, figure=fig, wspace=0.35)
fig.suptitle(
    "Experiment 4 — Repetitive Training Shifts Strategy from Model-Based to Model-Free",
    fontsize=12, fontweight="bold", y=0.98
)

# Panel A: w_mb decay with training repetitions
ax1 = fig.add_subplot(gs[0])
ax1.plot(reps, w_large,  color="#2ca02c", lw=2.2, label="Large set  (200 examples)")
ax1.plot(reps, w_medium, color="#ff7f0e", lw=2.2, label="Medium set  (50 examples)")
ax1.plot(reps, w_small,  color="#d62728", lw=2.2, label="Small set   (10 examples)")
ax1.axhline(0.5, color="gray", lw=1, ls="--", alpha=0.7, label="Equal MF / MB")
ax1.set_xlabel("Training repetitions")
ax1.set_ylabel("Model-based weight  w_mb")
ax1.set_title("A.  Habitization: MB Control Decays\nwith Repetitive Training")
ax1.legend(fontsize=9)
ax1.set_ylim(0, 1.05)
ax1.fill_between(reps, w_small, w_large, alpha=0.07, color="green",
                  label="Range across set sizes")

# Annotate transition zones
ax1.annotate("Goal-directed\n(model-based)", xy=(200, 0.82),
             fontsize=8.5, color="#2ca02c", fontstyle="italic")
ax1.annotate("Habitual\n(model-free)", xy=(1500, 0.12),
             fontsize=8.5, color="#d62728", fontstyle="italic")

# Panel B: interaction score vs w_mb
ax2 = fig.add_subplot(gs[1])
ax2.plot(w_vals, interaction_scores, "o-", color="#9467bd", lw=2, ms=6)
ax2.axhline(0, color="black", lw=0.8, ls="--")
ax2.fill_between(w_vals, 0, interaction_scores,
                  where=interaction_scores > 0, alpha=0.18, color="#9467bd")
ax2.set_xlabel("Model-based weight  w_mb")
ax2.set_ylabel("Interaction score\n(MB diagnostic from Daw task)")
ax2.set_title("B.  MB Weight Predicts\nDaw-Task Interaction Score")
ax2.set_xlim(0, 1)
ax2.annotate("Pure model-free", xy=(0.01, 0.002), fontsize=8.5, color="gray")
ax2.annotate("Pure model-based", xy=(0.72, interaction_scores[-1] + 0.005),
             fontsize=8.5, color="#9467bd")
plt.tight_layout(rect=[0, 0, 1, 0.95])
plt.savefig("figures/exp4_training_effect.png", bbox_inches="tight")
plt.close()
print("  → figures/exp4_training_effect.png saved.")


print("\nSummary Generating combined summary figure...")

# fig, axes = plt.subplots(2, 2, figsize=(12, 8))
fig, axes = plt.subplots(2, 2, figsize=(13, 9))

fig.suptitle("Summary of Computational Findings\nDopaminergic RL, Addiction, and the Model-Free / Model-Based Debate",
    fontsize=13, fontweight="bold"
)


ax=axes[0, 0]
n_checkpoints=10
checkpoints   = np.linspace(10, N_TRIALS, n_checkpoints, dtype=int)
td_at_cs=[]
td_at_reward=[]
for cp in checkpoints:
    _, d = run_td_learning(cp, ALPHA, GAMMA, CS_STEP, REWARD_STEP, N_STEPS)
    td_at_cs.append(d[-1, CS_STEP])
    td_at_reward.append(d[-1, REWARD_STEP])

ax.plot(checkpoints, td_at_cs,     "o-", color="green",  lw=2, label="TD error at CS")
ax.plot(checkpoints, td_at_reward, "s-", color="orange", lw=2, label="TD error at US")
ax.axhline(0, color="black", lw=0.8, ls="--")
ax.set_xlabel("Training trials")
ax.set_ylabel("Mean TD Error  δ")
ax.set_title("I.  TD Signal Migration:\nFrom Reward → Predictive Cue")
ax.legend(fontsize=9)


##top right 
ax = axes[0, 1]
pre  = smooth(prefs_coke[:COKE_START])
post = smooth(prefs_coke[COKE_START:])
x1   = np.arange(len(pre))
x2   = np.arange(len(post)) + COKE_START
ax.plot(x1, pre,  color="#4878CF", lw=1.8, label="Normal TD")
ax.plot(x2, post, color="#CF4848", lw=1.8, label="Cocaine (δ clamped)")
ax.axvline(COKE_START, color="red", lw=1.5, ls="--", label="Cocaine onset")
ax.set_xlabel("Episode")
ax.set_ylabel("P(take drug)")
ax.set_title("II.  Addiction: Drug Preference Locked\nAfter Cocaine-Disrupted TD")
ax.legend(fontsize=9)
ax.set_ylim(0, 1.05)

##bootom left 
ax = axes[1, 0]
all_sp2 = {k: [] for k in [(0,0),(0,1),(1,0),(1,1)]}
for _ in range(N_SUBJECTS):
    res = run_daw_task(N_TRIALS_DAW, w_mb=0.5, rng=rng)
    sp  = stay_probs(res)
    for k, v in sp.items():
        if not np.isnan(v): all_sp2[k].append(v)

vals = [
    np.mean(all_sp2[(1,1)]), np.mean(all_sp2[(0,1)]),
    np.mean(all_sp2[(1,0)]), np.mean(all_sp2[(0,0)]),
]
errs = [np.std(all_sp2[k])/np.sqrt(N_SUBJECTS) for k in [(1,1),(0,1),(1,0),(0,0)]]
xlabs = ["Common\nRewarded", "Common\nUnrewarded", "Rare\nRewarded", "Rare\nUnrewarded"]
bars  = ax.bar(xlabs, vals, color=["#4878CF","#4878CF","#CF4848","#CF4848"],
               alpha=0.75, yerr=errs, capsize=5)
ax.set_ylabel("P(stay)")
ax.set_title("III.  Daw Task (Mixed Agent):\nBehavior Reflects Both Strategies")
ax.set_ylim(0.3, 0.9)
ax.legend(handles=[
    mpatches.Patch(color="#4878CF", alpha=0.75, label="Common transition"),
    mpatches.Patch(color="#CF4848", alpha=0.75, label="Rare transition"),
], fontsize=9)

##bottom right
ax = axes[1, 1]
ax.plot(reps, perf_large,  color="#2ca02c", lw=2, label="Large set (diverse)")
ax.plot(reps, perf_medium, color="#ff7f0e", lw=2, label="Medium set")
ax.plot(reps, perf_small,  color="#d62728", lw=2, label="Small set (repetitive)")
ax.axhspan(0, 0.4, alpha=0.05, color="red",   label="Habitual zone")
ax.axhspan(0.6, 1, alpha=0.05, color="green", label="Goal-directed zone")
ax.set_xlabel("Training repetitions")
ax.set_ylabel("Correct suppression of devalued action")
ax.set_title("IV.  Training Effect: Diverse Training\nPreserves Goal-Directed Control")
ax.legend(fontsize=9)
ax.set_ylim(0, 1.05)

plt.tight_layout()
plt.savefig("figures/summary_all_findings.png", bbox_inches="tight")
plt.close()
print("  ----> figures/summary_all_findings.png saved.")









print("\n" + "=====================================================================================")
print("Key Numerical Findings:")
print("\n" + "=====================================================================================")

print("\n" + "=====================================================================================")

# """
# Experiment 1: TD Signal Migration
# """
V_final, d_final=run_td_learning(N_TRIALS, ALPHA, GAMMA, CS_STEP, REWARD_STEP, N_STEPS)
print(f"\nExp 1 — TD Signal Migration:")
print(f"TD error at CS (untrained): {deltas_naive[-1, CS_STEP]:.4f}")
print(f"TD error at CS (trained)  : {d_final[-1, CS_STEP]:.4f}")
print(f"  TD error at US (untrained): {deltas_naive[-1, REWARD_STEP]:.4f}")
print(f"  TD error at US (trained) : {d_final[-1, REWARD_STEP]:.4f}")
print(f"  TD error at US (omission):{d_omit[REWARD_STEP]:.4f}")


# """
# Experiment 2: Addiction
# """
p_drug_normal =np.mean(prefs_normal[-200:])
p_drug_coke   =np.mean(prefs_coke[-200:])
print(f"\nExp 2 — Addiction:")
print(f"Drug preference (normal, final 200 ep) :{p_drug_normal:.3f}")
print(f"Drug preference (cocaine, final 200 ep):{p_drug_coke:.3f}")
print(f"Cost sensitivity collapse: {1 - (coke_cost_curve[-1] / max(normal_cost_curve[-1], 0.001)):.1%}")


# """
# Experiment 3: Daw Task
# """
for label, w_mb in configs.items():
    res = run_daw_task(500, w_mb=w_mb, rng=rng)
    sp  = stay_probs(res)
    inter = (sp.get((1,1),0.5) - sp.get((0,1),0.5)) - (sp.get((1,0),0.5) - sp.get((0,0),0.5))
    print(f"\nExp 3 — Daw Task [{label.split(chr(10))[0]}]:")
    print(f" Stay|common+reward->{sp.get((1,1),float('nan')):.3f}")
    print(f"Stay|common+norew->{sp.get((0,1),float('nan')):.3f}")
    print(f"Stay|rare+reward -> {sp.get((1,0),float('nan')):.3f}")
    print(f"Stay|rare+norew ->{sp.get((0,0),float('nan')):.3f}")
    print(f"Interaction score ->{inter:.3f}")



# """
# Experiment 4: Training Effect
# """

print(f"\n Experiment  4 -- Training Effect (At 1000 reps):")
idx = 999
print(f"W Model Based (Small Set )={w_small[idx]:.2f}")

print(f"W Model Based (Medium set )={w_medium[idx]:.2f}")

print(f"W Model Based (Large set )={w_large[idx]:.2f}")

