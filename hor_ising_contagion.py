import numpy as np
import xgi
import networkx as nx
import random
from tqdm import tqdm



def run_modified_SIS(G, beta, T, I0):
    """
    Simulate a modified SIS model, without spontaneous recovery.
    The recovery probability is equal to the probability of not
    getting infected again by the neighbors. So, the only 
    parameter is beta.
    
    Parameters:
    -----------
    G (nx.Graph): the network.

    beta (float): infection rate.
    
    T (int): number of time-steps.

    I0 (float): fraction of initial infected nodes (between 0 and 1).
    -----------
    
    Returns (dict): Dictionary of nodes' time series keyed by nodes' IDs.
    """
    
    nodes = G.nodes
    N = len(nodes)
    # set initial conditions (1=infected, 0=healthy)
    NI0 = int(I0*N)
    state0 = [1]*NI0 + [0]*(N-NI0)
    random.shuffle(state0)
    # current state
    state = {n: x for n,x in zip(nodes, state0)}
    # time series dictionary
    TS = {n: [x] for n,x in state.items()}

    for t in tqdm(range(T)):
        for n in nodes:	
            I_neigs = [x for x in G.neighbors(n) if state[x]==1]
            infection = False
            for nI in I_neigs:
                if random.random() < beta:
                    TS[n].append(1)
                    infection = True
                    break
            if not infection:
                TS[n].append(0)

        # update current state
        state = {n: ts[-1] for n,ts in TS.items()}
        
    return TS




### --- HIGHER-ORDER SIS DYNAMICS --- ###


def get_p2_and_p3_correction(k2,k3,N):
    p3 = (2.*k3) / ((N-1.)*(N-2.))
    p2 = (k2 - 2.*k3) / ((N-1.)- 2.*k3)
    if (p2>=0) and (p3>=0):
        return p2, p3
    else:
        raise ValueError('Negative probability!')
        


class SimplagionModel():
    
    def __init__(self, node_neighbors_dict, triangles_list, I0_fraction):
        # parameters
        self.neighbors_dict = node_neighbors_dict
        self.triangles_list = triangles_list
        self.nodes = list(node_neighbors_dict.keys())
        self.N = len(node_neighbors_dict.keys())
        self.I0 = int(I0_fraction * self.N)
        

    def initial_setup(self, fixed_nodes_to_infect=None, print_status=False):
        #going to use this to store the agents in each state
        self.sAgentSet = set()
        self.iAgentSet = set()

        #start with everyone susceptible
        for n in self.nodes:
            self.sAgentSet.add(n)
        
        #infect nodes
        if fixed_nodes_to_infect==None: #the first time I create the model (the instance __init__)
            infected_this_setup=[]
            for ite in range(self.I0): #we will infect I agents
                #select one to infect among the supsceptibles
                to_infect = random.choice(list(self.sAgentSet))
                self.infectAgent(to_infect)
                infected_this_setup.append(to_infect)
        else: #I already have run the model and this is not the first run, I want to infect the same nodes
            infected_this_setup=[]
            for to_infect in fixed_nodes_to_infect:
                self.infectAgent(to_infect)
                infected_this_setup.append(to_infect)
        if print_status: print ('Setup:', self.N, 'nodes', self.I0, 'infected. Initial infected list:', infected_this_setup)
        return infected_this_setup

    
    def infectAgent(self,agent):
        self.iAgentSet.add(agent)
        self.sAgentSet.remove(agent)
        return 1

    
    def recoverAgent(self,agent):
        self.sAgentSet.add(agent)
        self.iAgentSet.remove(agent)
        return -1

    
    def run(self, t_max, beta2, beta3, mu, print_status):
        self.t = 0
        self.t_max = t_max
        # set initial conditions
        self.initial_setup()
        # dictionary containing the time series of each node
        TS = {n: [1] for n in self.iAgentSet}
        for n in self.sAgentSet: 
                TS[n] = [0]

        while self.t<self.t_max:
            newIlist = set()
            
            # MY CODE: if every node is S restart the contagion process, changing the seed
            if len(self.iAgentSet) == 0:
                self.initial_setup()
                print("every node is \"S\", restarting the process with new random seed.")
            
            #STANDARD CONTAGION
            #we only need to loop over the agents who are currently infectious
            for iAgent in self.iAgentSet:
                #expose their network neighbors
                for agent in self.neighbors_dict[iAgent]: 
                    #given that the neighbor is susceptible
                    if agent in self.sAgentSet:
                        #infect it with probability beta2
                        if (random.random() <= beta2):
                            newIlist.add(agent)
              
            #TRIANGLE CONTAGION
            for triangle in self.triangles_list:
                n1, n2, n3 = triangle
                if n1 in self.iAgentSet:
                    if n2 in self.iAgentSet:
                        if n3 in self.sAgentSet:
                            #infect n3 with probability beta3
                            if (random.random() <= beta3): 
                                newIlist.add(n3)
                    else:
                        if n3 in self.iAgentSet:
                            #infect n2 with probability beta3
                            if (random.random() <= beta3): 
                                newIlist.add(n2)
                else:
                    if (n2 in self.iAgentSet) and (n3 in self.iAgentSet):
                        #infect n1 with probability beta3
                        if (random.random() <= beta3): 
                            newIlist.add(n1)
                
            # Update only now the nodes that have been infected
            for n_to_infect in newIlist:
                self.infectAgent(n_to_infect)
            
            
            # for recoveries (don't stop recovery even if everyone is infected)
            newRlist = set()
            for recoverAgent in self.iAgentSet:
                # if the agent has just been infected it will not recover this time
                if recoverAgent in newIlist:
                    continue
                else:
                    if (random.random() <= mu): 
                        newRlist.add(recoverAgent)

            # Update only now the nodes that have recovered
            for n_to_recover in newRlist:
                self.recoverAgent(n_to_recover)

            # increment the time
            self.t += 1

            # MY CODE
            for n in self.iAgentSet: 
                    TS[n].append(1)
            for n in self.sAgentSet: 
                    TS[n].append(0)
            

        #and when we're done, return all of the relevant information
        if print_status: print('beta2 = ', beta2, ' beta3 = ', beta3, ' Done!', len(self.iAgentSet), 'infected agents left')

        return TS





### --- HIGHER-ORDER ISING DYNAMICS --- ###


def delta(x):
    """
    Returns 1 if all elements of x are equal, 0 otherwise.

    Parameters:
    ----------
    x : list
        A list of elements.

    Returns:
    -------
    int
        1 if all elements of x are equal, 0 otherwise.
    """
    return int(x.count(x[0]) == len(x))
    


def delta_E_n(H, J2, J3, s, n, symmetry):
    """
    Returns the delta of energy between the system 'H' with spin values 's'
    and the same configuration but with spin 'n' flipped.
    Does not modify the value of spin 'n' in 's'.

    Parameters:
    ----------
    H: the network (nx.Graph) or hypergraph (xgi.Hypergraph)
       with hyperedge sizes 2 and 3.

    J2 (float): coupling constant through edges.

    J3 (float): coupling constant through 3-hyperedges.

    s (dict): dictionary containing the values of spins keyed by node IDs.

    n (node ID): spin to flip.

    symmetry (bool): whether to use a Hamiltonian that preserves the symmetry 
                     for spin inversion (default True). It affects the 
                     computation of the energy of the higher-order trianges.
    -------

    Returns (float): The energy difference E(-n) - E(n).
    """
    neig3 = []
    
    if isinstance(H, nx.Graph):
        neig2 = list(H.neighbors(n))
        
    elif isinstance(H, xgi.Hypergraph):
        neig2 = []
        for ngb in xgi.edge_neighborhood(H, n):
            if len(ngb)==1:
                neig2.append(list(ngb)[0])
            elif len(ngb)==2:
                neig3.append(list(ngb))

    dE = 2 * J2 * sum([s[n]*s[j] for j in neig2])
    if symmetry:
        dE += 2 * J3 * sum( [delta([s[n], s[j[0]], s[j[1]]]) - delta([-s[n], s[j[0]], s[j[1]]]) for j in neig3] )
    else:
        dE += 2 * J3 * sum( [s[n]*s[j[0]]*s[j[1]] for j in neig3] )
    
    return dE
    
    

def simulate_ising(H, J2, J3, T, beta=1.0, s=None, algorithm='glauber', update='synch', symmetry=False, h_ext=0.):
    """
    Simulate the Ising dynamics on a network or a hypergraph.

    Parameters:
    ----------
    H: the network (nx.Graph) or hypergraph (xgi.Hypergraph)
       with hyperedge sizes 2 and 3.

    J2 (float): coupling constant through edges.

    J3 (float): coupling constant through 3-hyperedges.
    
    T (int): number of time-steps.

    beta (float): inverse temperature. Default is 1.0.

    s (dict): intial conditions, i.e., spins keyed by nodes IDs.
              If None (default) spins are initialized randomly.

    algorithm: type of dynamics. Can be either 'glauber' (default)
               or 'hastings'.

    update: how to update the spins. Can be 'synch' (default)
            for synchronous update, 'asynch' for asynchronous,
            or 'hybrid' for synchronous update of non-neighboring
            nodes (as described in https://arxiv.org/abs/2401.11588).

    symmetry (bool): whether to preserve or not the symmetry for spin
                     inversion (default True). It affects the computation
                     of the energy of the higher-order triangles.

    h_ext (float): external magnetic field (default=0).
    ----------
    
    Returns (dict): Dictionary of time series keyed by nodes' IDs.
    """
    nodes = list(H.nodes)
    if isinstance(H, nx.Graph):
        neighbors_dict = {n: list(H.neighbors(n)) for n in nodes}
    else:
        neighbors_dict = {n: list(H.nodes.neighbors(n)) for n in nodes}

    # set initial conditions
    if s is None:
        s_init = np.random.choice(a=[-1, +1], size=len(nodes))
        spins = {n: s for n,s in zip(nodes, s_init)}
    else:
        spins = s.copy()
    TS = {n: [s] for n,s in spins.items()}
    
    for t in tqdm(range(T)):
        np.random.shuffle(nodes)
        if update=='hybrid':
            # select set of non-neighboring nodes
            pot_flips = []
            no_flip = set()
            for n in nodes:
                if n not in no_flip:
                    pot_flips.append(n)
                    no_flip |= set(neighbors_dict[n])
        else:
            pot_flips = nodes

        to_flip = []
        for n in pot_flips:
            dE = delta_E_n(H, J2, J3, spins, n, symmetry)
            # add external field
            dE += 2 * h_ext * spins[n]
            if algorithm=='glauber':
                p = 1. / ( 1. + np.exp(beta * dE) )
            elif algorithm=='hastings':
                p = np.exp(-beta * dE)
            # succesful flip
            if np.random.random() < p:
                if update=='synch':
                    to_flip.append(n)
                elif update=='asynch' or update=='hybrid':
                    spins[n] *= -1

        if update=='synch':
            for n in to_flip:
                spins[n] *= -1
                
        for n in nodes:
            TS[n].append(spins[n])

    return (TS)




### --- MODELS TO GENERATE HYPERGRAPHS WITH COMMUNITIES AND TO RANDOMIZE A HYPERGRAPH --- ###


def community_hypergraph(community_sizes, p, sizes, seed=None):
    """
    Generates a hypergraph with community structure.
    Each hyperedge of size "sizes[i]" is assigned to one of the communities with 
    probability p and in this case it involves only nodes in the community
    (nodes chosen at random). In this case the community is chosen at random.
    With probability 1-p the hyperedge includes nodes randomly chosen
    within the whole set of nodes.

    Parameters:
    -------------
    community_sizes (list of int):
        list containing the number of nodes in each community.
        The total number of nodes in the hypergraph is N=sum(communities).

    p (float):
        probability that a hyperedge invoves only nodes of a given community.

    sizes (list of int):
        list containing the sizes of the hyperedges. The total number of
        hyperedges in the hypergraph is E=len(sizes).

    seed (int):
        seed for random number generator.
    """

    if seed is not None:
        np.random.seed(seed)
        
    nodes = range(sum(community_sizes))
    edges = []
    offset = 0
    comms = []
    for l in community_sizes:
        comms.append( list(range(offset, offset+l)) )
        offset = comms[-1][-1] + 1
        
    i = 0
    rnd = np.random.random()
    while i<len(sizes):
        s = sizes[i]
        # edge assigned to a community
        if rnd<p:
            # select community c
            idx = np.random.choice(len(comms))
            c = comms[idx]
            e = list( np.random.choice(c, size=s, replace=False) )
        # edge assigned to random nodes
        else:
            e = list( np.random.choice(nodes, size=s, replace=False) )
        e.sort()
        if not e in edges:
            edges.append(e)
            i+=1
            # to avoid possible bias when communities get dense
            # I extract a new random number only if the edge is accepted
            rnd = np.random.random()

    H = xgi.Hypergraph()
    H.add_nodes_from(nodes)
    H.add_edges_from(edges)
    return H    



def flag_hypergraph(Gr, ns, seed=None):
    
    """
    Generate a flag (or clique) hypergraph from a
    NetworkX graph by replacing cliques with hyperedges.

    Parameters
    ----------
    Gr : Networkx Graph.

    ns: can be either list of int where the s-th entry is the number of (s+3)-cliques 
        promoted to hyperedges; or list of floats, where each entry is the fraction of
        total cliques to be promoted at that order.

    Returns
    -------
    H : the clique-promoted Hypergraph in xgi format.
    """
    G = Gr.copy()
    
    if seed is not None:
        np.random.seed(seed)

    cliques = []
    for clq in nx.enumerate_all_cliques(G):  # sorted by size
        if len(clq) <= 2: continue           # don't add singletons nor pairs
        elif len(clq) <= len(ns)+2:
            cliques.append(clq)
        else: break

    # store cliques per order
    cliques_s = defaultdict(list)
    for x in cliques:
        cliques_s[len(x)].append(x)
    
    if isinstance(ns[0], float):
        for i in range(len(ns)):
            ns[i] = int(ns[i]*len(cliques_s[i+3]))
            
    hedges_to_add = []       # list of cliques to promote
    edges_to_remove = set()  # when promoting a clique, remove the original (pairwise) edges            

    for i, nc in enumerate(ns):        
        if nc==0: continue
        s = i + 3  # clique size
        # select cliques to promote
        idxs = np.random.choice(len(cliques_s[s]), nc, replace=False)
        to_add = [cliques_s[s][idx] for idx in idxs]
        hedges_to_add += to_add
        edges_to_remove |= set([e for j in to_add for e in combinations(j, 2)])
            
    nodes = G.nodes()
    G.remove_edges_from(list(edges_to_remove))
    edges_G = G.edges()
    H = xgi.Hypergraph()
    H.add_nodes_from(nodes)
    H.add_edges_from(edges_G)
    H.add_edges_from(hedges_to_add)
    
    return H



def randomized_hypergraph(H, f, seed=None):
    """
    A ranodmized version of the input hypergraph/network H.
    This function reshuffle a fraction 'f' of hyperdges in H,
    placing them randomly over the nodes while preserving their sizes.

    Parameters:
    -------------
    H (xgi.Hypergraph or networkx.Graph) : the input hypergraph or network.

    f (float) : the fraction of hyperedges to reshuffle.

    seed (int): seed for random choices.
    -------------

    Returns: the reshuffled hypergraph.
    """
    if seed is not None:
        np.random.seed(seed)

    if isinstance(H, nx.Graph):
        H1 = xgi.Hypergraph()
        H1.add_nodes_from(list(H.nodes))
        H1.add_edges_from(list(H.edges))
    else:
        H1 = H.copy()

    nodes = list(H1.nodes)
    edges = [sorted(list(i)) for i in H1.edges.members()]
    ne = int(f*len(edges))
    idxs_to_shuff = np.random.choice(len(edges), ne, replace=False)
    sizes = [len(edges[i]) for i in idxs_to_shuff]
    H2 = H1.copy()
    H2.remove_edges_from(idxs_to_shuff)
    i=0
    while i < len(idxs_to_shuff):
        e = set(np.random.choice(nodes, size=sizes[i], replace=False))
        # avoid double edges
        if e not in H2.edges.members():
            H2.add_edge(e)
            i+=1

    if isinstance(H, nx.Graph):
        H2 = xgi.to_graph(H2)
        
    return H2
