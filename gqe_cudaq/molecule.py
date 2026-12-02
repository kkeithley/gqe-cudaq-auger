

class Molecule:
    def __init__(self, geometry, basis, nele_cas, norb_cas):
        tuples = []
        for g in geometry:
            t = (g[0], (g[1][0], g[1][1], g[1][2]))
            tuples.append(t)
        self.geometry = tuples
        self.basis = basis
        self.nele_cas = nele_cas
        self.norb_cas = norb_cas