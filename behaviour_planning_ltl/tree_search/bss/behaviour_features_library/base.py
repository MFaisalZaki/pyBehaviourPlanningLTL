
class DimensionConstructorTreeSearch:
    def __init__(self, name, additional_information):
        self.name = name
        self.additional_information = additional_information
        self.var_domain_generator = None
        self.var_domain_values = set()
        self.logs = []
        self.plan_found_str = f"plan_found_{''.join(filter(lambda c: c.isupper(), name))}".lower()
        self.init_state, _ = self.additional_information['env'].reset()
        self.env = self.additional_information['env']
    
    def __len__(self):
        return len(self.var_domain_values)
    
    def get_domain(self):
        return list(self.var_domain_values)

    def extract_ltl(self, t, action_trace, states_trace):
        raise NotImplementedError

    def extract_behaviour_ltl(self, ltl_trace):
        raise NotImplementedError
    
    def extract_initial_ltl(self):
        raise NotImplementedError
