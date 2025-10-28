import random
import numpy as np

epsilon = 0.05
actions = ['C', 'D']
TYPE_SELFISH = 'Selfish'
TYPE_BR = 'BR'
#payoff matrix for repeated stochastic donation game
payoffs = {
    ('C', 'C'): (3, 3),
    ('C', 'D'): (0, 5),
    ('D', 'C'): (5, 0),
    ('D', 'D'): (1, 1)
}

def payoff_recieved(agent_type, real_i, real_j, belief_i,num_pair):
    if agent_type == TYPE_SELFISH:
        return payoffs[(real_i, real_j)][num_pair]
    if agent_type == TYPE_BR:
        other = abs(num_pair -1)
        return payoffs[(real_i, real_j)][num_pair] + (belief_i * payoffs[(real_i, real_j)][other])

def rational_action(agent_type, belief):
    if agent_type == TYPE_SELFISH:
        return 'D'
    if agent_type == TYPE_BR:
        if belief is not None and belief >= 0.38:
            return 'C'
        else:
            return 'D'

def with_error(a):
    if random.random() < epsilon:
        if a=='C':
            return 'D'
        else:
            return 'C'
    return a

def obsn_likelihood(obs, agent_type, belief): 
    intended = rational_action(agent_type, belief)
    if obs==intended:
        return 1 - epsilon #no action error
    else:
        return epsilon

def bayes_update(prior, observed_action):
    pBR = prior #probability that opponent is BR
    pS = 1 - pBR #probability that opponent is Selfish

    assumed_belief = pBR 

    L_BR = obsn_likelihood(observed_action, TYPE_BR, assumed_belief)
    L_S  = obsn_likelihood(observed_action, TYPE_SELFISH, assumed_belief)

    numerator = L_BR * pBR
    denom = numerator + L_S * pS #normalisation 

    if denom>0:
        return numerator/denom
    return prior


def run_game(pairing, T=10, seed=None):
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)

    b_i=b_j=0.5 #t=0 beliefs

    coop = np.zeros(T)
    num_actions=0
    num_coops=0
    belief_i = np.zeros(T)
    # belief_i[0]=0.5
    belief_j = np.zeros(T)
    # belief_j[0]=0.5
    payoff_i = np.zeros(T)
    payoff_j = np.zeros(T)

    for t in range(T):
        a_i= rational_action(pairing[0], b_i if pairing[0]==TYPE_BR else None)
        a_j= rational_action(pairing[1], b_j if pairing[1]==TYPE_BR else None)
        num_actions+=1
        real_i= with_error(a_i)
        real_j= with_error(a_j)

        if(real_i=='C' and real_j=='C'):
            num_coops+=1
        coop[t]= num_coops/num_actions

        r_i, r_j = payoff_recieved(pairing[0], real_i, real_j, b_i,0), payoff_recieved(pairing[1], real_j, real_i, b_j,1)
        payoff_i[t]= r_i
        payoff_j[t]= r_j

        if pairing[0]== TYPE_BR:
            b_i= bayes_update(b_i, a_j)
        if pairing[1]== TYPE_BR:
            b_j= bayes_update(b_j, a_i)

        if pairing[0]== TYPE_BR or pairing[1]== TYPE_BR:
            if pairing[0]== TYPE_BR: 
                belief_i= b_i
            if pairing[1]== TYPE_BR: 
               belief_j= b_j
        else:
            belief_i= 0.0
            belief_j= 0.0

    return coop, belief_i, belief_j, payoff_i, payoff_j
