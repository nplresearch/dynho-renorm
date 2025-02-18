import numpy as np
import xgi
from tqdm import tqdm



def delta(x):
    """Returns 1 if all elements of x are equal, 0 otherwise.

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


    
class ConservedSymmetryState:
    """Class for the Ising model with conserved symmetry."""

    def __init__(self, H, J1, J2, h=0.0, beta=1.0, s=None):
        """Initializes the Ising model with conserved symmetry.

        Parameters:
        ----------
        H: xgi.Hypergraph, xgi.SimplicialComplex
            The higher-order structure on which the Ising model is defined.
        J1: float
            The coupling constant for the pairwise interactions.
        J2: float
            The coupling constant for the triplet interactions.
        h: float
            The external magnetic field (default: 0.).
        beta: float
            The inverse temperature (default: 1.)
        s: np.array or None
            The initial state of the spins. If None (default), the spins are initialized randomly.

        Returns:
        -------
        None
        """
        self.H = H.copy()
        self.N = H.num_nodes
        self.nodes = list(H.nodes)
        self.J1 = J1
        self.J2 = J2
        self.h = h
        self.beta = beta
        if s is None:
            spins = np.random.choice(a=[-1, +1], size=H.num_nodes)
            self.s = {n: s for n in H.nodes for s in spins}
        else:
            self.s = s.copy()

    def get_s(self):
        """Returns the current state of the spins.

        Parameters:
        ----------
        None

        Returns:
        -------
        np.array
            The current state of the spins.
        """
        return self.s.copy()

    def get_energy(self):
        """Returns the energy of the system.

        Parameters:
        ----------
        None

        Returns:
        -------
        float
            The energy of the system.
        """
        energy = -self.h * np.sum( list(self.s.values()) )
        pairs = self.H.edges.filterby("size", 2).members()
        pairs = [list(i) for i in pairs]
        energy -= self.J1 * np.sum(
            [2 * delta([self.s[i[0]], self.s[i[1]]]) - 1 for i in pairs]
        )
        triplets = self.H.edges.filterby("size", 3).members()
        triplets = [list(i) for i in triplets]
        energy -= self.J2 * np.sum(
            [
                2 * delta([self.s[i[0]], self.s[i[1]], self.s[i[2]]]) - 1
                for i in triplets
            ]
        )
        return energy

    def MCMCsweep(self, algorithm, update):
        """Performs a time step of the Ising model.

        Parameters:
        ----------
        algorithm: str
            Algorithm to specify the rule for the updating of spins.
            Can be either "glauber" or "hastings".
        update: str
            Whether to update the spins simultaneously
            ("synch") or sequentially ("asynch"). 
        -------
        """
        nodes = self.nodes
        to_flip = []  # in case of synch update
        current_energy = self.get_energy()
        np.random.shuffle(nodes)  # in case of asynch update
        for i in nodes:
            # flip the candidate spin
            self.s[i] *= -1
            candidate_energy = self.get_energy()
            if algorithm=='hastings':
                p = np.exp(-self.beta * (candidate_energy - current_energy))
            elif algorithm=='glauber':
                p = 1. / ( 1. + np.exp(self.beta * (candidate_energy - current_energy)) )
            else:
                print('Invalid algorithm!')
                break
            
            if np.random.random() > p:  # unsuccesfu flip
                self.s[i] *= -1
            else:                       # succesful flip
                if update=='synch':
                    to_flip.append(i)
                    self.s[i] *= -1               
        if update=='synch':
            for i in to_flip:
                self.s[i] *= -1
            




def simulate_ising(state, T, algorithm='glauber', update='synch'):
    """
    Simulate the Ising model.

    Parameters:
    ----------
    state: ConservedSymmetryState
        The state to equilibrate.
    T: int
        Number of time-steps.
    algorithm: str
        Algorithm to specify the rule for the updating of spins.
        Can be either "glauber" (default) or "hastings".
    update: str
        Whether to update the spins simultaneously
        ("synch", default) or sequentially ("asynch"). 

    Returns:
    -------
    TS: dict
        Dictionary of timeseries keyed by noides IDs.
    """
    count = 0
    break_count = 0
    niter = 0
    E = state.get_energy()
    min_E = max_E = E
    spins = state.get_s()
    TS = {k: [v] for k,v in spins.items()}

    for t in tqdm(range(T)):
        state.MCMCsweep(algorithm=algorithm, update=update)
        new_spins = state.get_s()
        for n in TS.keys():
            TS[n].append( new_spins[n] )
        
    return (TS)
    