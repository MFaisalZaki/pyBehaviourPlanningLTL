from collections import defaultdict
from pylogics.parsers import parse_pltl
from pylogics.parsers.pltl import _PLTLTransformer

class DimensionConstructor:
    def __init__(self, name, additional_information):
        self.name = name
        self.additional_information = additional_information
        self.var_domain_generator = None
        self.var_domain_values = set()
        self.logs = []
    
    def __len__(self):
        return len(self.var_domain_values)
    
    def get_domain(self):
        return self.var_domain_values

    def extract_ltl(self, t, states_trace):
        raise NotImplementedError

    def extract_behaviour_ltl(self, ltl_trace):
        raise NotImplementedError

    def init_value(self):
        raise NotImplementedError

