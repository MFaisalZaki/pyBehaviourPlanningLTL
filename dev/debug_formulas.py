from flloat.parser.ltlf import LTLfParser

trace = [
    {"cost_is_0": True},
    {"cost_is_1": True},
    {"cost_is_2": True},
    {"cost_is_3": True, "final_cost": True},
    {"cost_is_4": True},
]

trace = [
    {"a": False},
    {"b": False},
    {"b": True}
]

formula = LTLfParser()("G(!a U b) | G(!a & !b)")
o = [formula.truth(trace[:i+1]) for i in range(len(trace))]

formula = LTLfParser()("cost_is_3 -> G(final_cost)")

# Now we need a formula that would reject cost is 1 but accept more than 1 and less than 0
# how to write this LTL fomrula

# cost_is_1 -> !cost_is_0 & !cost_is_2
# cost_is_1 -> !(cost_is_0 | cost_is_2)
# cost_is_1 -> !(cost_is_0 | cost_is_2)
# cost_is_1 -> !(cost_is_0 | cost_is_2)

# We need to mark that this is the final cost of the plan.


pass