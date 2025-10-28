import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from game_rounds import run_game, TYPE_BR, TYPE_SELFISH

T = 10
N_SIM = 17

pairings = {
    'BR-BR': (TYPE_BR, TYPE_BR),
    'BR-Selfish': (TYPE_BR, TYPE_SELFISH),
    'Selfish-Selfish': (TYPE_SELFISH, TYPE_SELFISH),
    'Selfish-BR': (TYPE_SELFISH, TYPE_BR),
}

results = {}
#commenting out seed values used in the experiment conducted twice PLEASE UNCOMMENT ONE OF THESE BFORE RUNNING
# seeds={11, 42, 34, 38, 19, 27, 24, 46, 6, 3, 14, 13, 7, 48, 31, 1, 20}
# seeds={115, 147, 171, 24, 1, 85, 106, 19, 175, 75, 72, 156, 78, 23, 95, 151, 124}
for name, pair in pairings.items():
    coop_acc = np.zeros(T)
    belief_i_acc = np.zeros(T)
    belief_j_acc = np.zeros(T)
    payoff_i_acc = np.zeros(T)
    payoff_j_acc = np.zeros(T)

    for seed in seeds:
        c, b1, b2, p1, p2 = run_game(pair, T=T, seed=seed)
        coop_acc += c
        belief_i_acc += b1
        belief_j_acc += b2
        payoff_i_acc += p1
        payoff_j_acc += p2

    results[name] = {
        'cooperation_rate': coop_acc/N_SIM,
        'belief_1': belief_i_acc/N_SIM,
        'belief_2': belief_j_acc/N_SIM,
        'payoff_1': payoff_i_acc/N_SIM,
        'payoff_2': payoff_j_acc/N_SIM,
    }

# Plot results
plt.style.use('seaborn-v0_8-darkgrid')
time = np.arange(1, T + 1)

for name, res in results.items():
    fig, axs = plt.subplots(3, 1, figsize=(7, 10))
    fig.suptitle(f"Results for {name}", fontsize=14, fontweight='bold')

    # Cooperation rate
    axs[0].plot(time, res['cooperation_rate'], 'b-o')
    axs[0].set_title("Average Cooperation Rate")
    axs[0].set_xlabel("Round")
    axs[0].set_ylabel("Cooperation fraction")

    # Beliefs (if any BR agent)
    axs[1].plot(time, res['belief_1'], 'r-', label="Player 1 belief (P[opp is BR])")
    axs[1].plot(time, res['belief_2'], 'g--', label="Player 2 belief (P[opp is BR])")
    axs[1].set_title("Belief Evolution")
    axs[1].set_xlabel("Round")
    axs[1].set_ylabel("Belief value")
    axs[1].legend()

    # Payoffs
    axs[2].plot(time, res['payoff_1'], 'r-', label="Player 1 payoff")
    axs[2].plot(time, res['payoff_2'], 'g--', label="Player 2 payoff")
    axs[2].set_title("Average Payoffs")
    axs[2].set_xlabel("Round")
    axs[2].set_ylabel("Payoff")
    axs[2].legend()

    plt.tight_layout(rect=[0, 0, 1, 0.97])
    plt.show()
