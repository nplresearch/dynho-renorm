import numpy as np
import xgi


class BrokenSymmetryState:
    """Class for the Ising model with broken symmetry."""

    def __init__(self, H, J1, J2, h=0.0, beta=1.0, s=None):
        """Initializes the Ising model with broken symmetry.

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
        s: dictionary or None
            The initial state of the spins keyed by the nodes' labels. 
            If None (default), the spins are initialized randomly.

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

    def get_magnetization(self):
        """Returns the magnetization of the system.

        Parameters:
        ----------
        None

        Returns:
        -------
        float
            The magnetization of the system.
        """
        return np.average(list(self.s.values()))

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
        energy = -self.h * np.sum(list(self.s.values()))
        pairs = self.H.edges.filterby("size", 2).members()
        pairs = [list(i) for i in pairs]
        energy -= self.J1 * np.sum(self.s[i[0]] * self.s[i[1]] for i in pairs)
        triplets = self.H.edges.filterby("size", 3).members()
        triplets = [list(i) for i in triplets]
        energy -= self.J2 * np.sum(
            self.s[i[0]] * self.s[i[1]] * self.s[i[2]] for i in triplets
        )
        return energy

    def MCMCsweep(self, niter=1, verbose=False):
        """Performs a Monte Carlo sweep of the Ising model.

        Parameters:
        ----------
        niter: int
            The number of iterations (sweeps) to perform (default: 1).
        verbose: bool
            If True, prints the details of the sweep (default: False).

        Returns:
        -------
        int
            The number of attempts to flip a spin.
        int
            The number of successful flips.
        """
        order = self.nodes
        nattempts = 0
        nflips = 0
        current_energy = self.get_energy()
        for iter in range(niter):
            np.random.shuffle(order)
            for _, i in enumerate(order):
                # flip the candidate spin
                self.s[i] *= -1
                candidate_energy = self.get_energy()
                a = min(1, np.exp(-self.beta * (candidate_energy - current_energy)))
                if np.random.random() < a:  # succesfull flip
                    if verbose == True:
                        print(
                            "Iteration:",
                            iter,
                            "\t Node:",
                            i,
                            "\t Current energy:",
                            current_energy,
                            "\t Candidate energy:",
                            candidate_energy,
                            "\t Succesfull flip",
                        )
                    current_energy = candidate_energy
                    nflips += 1
                else:
                    if verbose == True:
                        print(
                            "Iteration:",
                            iter,
                            "\t Node:",
                            i,
                            "\t Current energy:",
                            np.round(current_energy, 1),
                            "\t Candidate energy:",
                            np.round(candidate_energy, 1),
                            "\t Unsuccesfull flip",
                        )
                    self.s[i] *= -1
                nattempts += 1
            return nattempts, nflips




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

    def get_magnetization(self):
        """Returns the magnetization of the system.

        Parameters:
        ----------
        None

        Returns:
        -------
        float
            The magnetization of the system.
        """
        return np.average( list(self.s.values()) )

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

    def MCMCsweep(self, niter=1, verbose=False):
        """Performs a Monte Carlo sweep of the Ising model.

        Parameters:
        ----------
        niter: int
            The number of iterations (sweeps) to perform (default: 1).
        verbose: bool
            If True, prints the details of the sweep (default: False).

        Returns:
        -------
        int
            The number of attempts to flip a spin.
        int
            The number of successful flips.
        """
        order = self.nodes
        nattempts = 0
        nflips = 0
        current_energy = self.get_energy()
        for iter in range(niter):
            np.random.shuffle(order)
            for _, i in enumerate(order):
                # flip the candidate spin
                self.s[i] *= -1
                candidate_energy = self.get_energy()
                a = min(1, np.exp(-self.beta * (candidate_energy - current_energy)))
                if np.random.random() < a:  # succesfull flip
                    if verbose == True:
                        print(
                            "Iteration:",
                            iter,
                            "\t Node:",
                            i,
                            "\t Current energy:",
                            current_energy,
                            "\t Candidate energy:",
                            candidate_energy,
                            "\t Succesfull flip",
                        )
                    current_energy = candidate_energy
                    nflips += 1
                else:
                    if verbose == True:
                        print(
                            "Iteration:",
                            iter,
                            "\t Node:",
                            i,
                            "\t Current energy:",
                            np.round(current_energy, 1),
                            "\t Candidate energy:",
                            np.round(candidate_energy, 1),
                            "\t Unsuccesfull flip",
                        )
                    self.s[i] *= -1
                nattempts += 1
            return nattempts, nflips




def equilibrate_MCMC(
    state,
    wait=500,
    nbreak=2,
    max_niter=np.inf,
    force_niter=None,
    epsilon=0,
    mcmc_args={},
    callback=None,
    verbose=False,
):
    """Equilibrate a Markov Chain Monte Carlo simulation.

    Parameters:
    ----------
    state: BrokenSymmetryState or ConservedSymmetryState
        The state to equilibrate.
    wait: int
        Number of iterations to wait for a record-breaking event
        (default: 500).
    nbreak: int
        Number of record-breaking events to wait for before
        considering the system equilibrated (default: 2).
    max_niter: int
        Maximum number of iterations to perform (default: np.inf).
    force_niter: int
        If given, will force the algorithm to run this exact number of iterations.
    epsilon: float
        Energy tolerance for record-breaking events (default: 0).
    mcmc_args: dict
        Arguments to pass to the MCMC_sweep method (default: {}).
    callback: function
        A function to call after each iteration (default: None).
    verbose: bool
        If True, print the details of the sweep (default: False).

    Returns:
    -------
    None
    """
    count = 0
    break_count = 0
    niter = 0
    E = state.get_energy()
    min_E = max_E = E
    spins = state.get_s()
    TS = {k: [v] for k,v in spins.items()}

    while count < wait:
        state.MCMCsweep(**mcmc_args)
        E = state.get_energy()
        new_spins = state.get_s()
        for n in TS.keys():
            TS[n].append( new_spins[n] )

        niter += 1

        if force_niter is not None:
            max_E = max(E, max_E)
            min_E = min(E, min_E)
            if niter >= force_niter:
                break

        else:
            if E > max_E + epsilon:
                max_E = E
                count = 0
            elif E < min_E - epsilon:
                min_E = E
                count = 0
            else:
                count += 1

            if count >= wait:
                break_count += 1
                if break_count < nbreak:
                    count = 0
                    min_E = max_E = E

        if callback is not None:
            callback(state)

        if verbose is True:
            print(
                (
                    "niter: %5d  count: %4d  breaks: %2d  min_E: %#8.8g  "
                    + "max_E: %#8.8g  E: %#8.8g"
                )
                % (niter, count, break_count, min_E, max_E, E)
            )

        if niter >= max_niter:
            break

    return (TS)
    