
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

formula = LTLfParser()("F((!a U b))")
o = [formula.truth(trace[:i+1]) for i in range(len(trace))]


# str1 = "at(pallet0:pallet,depot0:depot) ^ available(hoist2:hoist) ^ at(hoist0:hoist,depot0:depot) ^ clear(crate0:crate) ^ at(crate0:crate,distributor0:distributor) ^ available(hoist1:hoist) ^ clear(pallet2:pallet) ^ at(hoist2:hoist,distributor1:distributor) ^ at(crate1:crate,depot0:depot) ^ on(crate0:crate,pallet1:pallet) ^ at(hoist1:hoist,distributor0:distributor) ^ at(truck0:truck,distributor1:distributor) ^ at(truck1:truck,depot0:depot) ^ at(pallet1:pallet,distributor0:distributor) ^ clear(crate1:crate) ^ on(crate1:crate,pallet0:pallet) ^ at(pallet2:pallet,distributor1:distributor) ^ available(hoist0:hoist)".split(' ^ ')
# str2 = "clear(crate0:crate) ^ at(pallet1:pallet,distributor0:distributor) ^ at(pallet0:pallet,depot0:depot) ^ at(truck0:truck,distributor1:distributor) ^ on(crate0:crate,pallet1:pallet) ^ clear(pallet2:pallet) ^ available(hoist1:hoist) ^ at(crate0:crate,distributor0:distributor) ^ on(crate1:crate,pallet0:pallet) ^ at(truck1:truck,depot0:depot) ^ at(hoist0:hoist,depot0:depot) ^ at(hoist2:hoist,distributor1:distributor) ^ available(hoist0:hoist) ^ at(pallet2:pallet,distributor1:distributor) ^ clear(crate1:crate) ^ available(hoist2:hoist) ^ at(hoist1:hoist,distributor0:distributor) ^ at(crate1:crate,depot0:depot)".split(' ^ ')

str3 =  "at(pallet1:pallet,distributor0:distributor) ^ at(hoist2:hoist,distributor1:distributor) ^ available(hoist2:hoist) ^ clear(pallet2:pallet) ^ on(crate1:crate,pallet0:pallet) ^ at(hoist1:hoist,distributor0:distributor) ^ at(crate0:crate,distributor0:distributor) ^ available(hoist1:hoist) ^ at(pallet0:pallet,depot0:depot) ^ clear(crate0:crate) ^ at(pallet2:pallet,distributor1:distributor) ^ available(hoist0:hoist) ^ at(truck0:truck,distributor1:distributor) ^ clear(crate1:crate) ^ at(crate1:crate,depot0:depot) ^ at(hoist0:hoist,depot0:depot) ^ on(crate0:crate,pallet1:pallet) ^ at(truck1:truck,depot0:depot)".split(' ^ ')
str4 = "at(pallet1:pallet,distributor0:distributor) ^ at(pallet0:pallet,depot0:depot) ^ at(hoist0:hoist,depot0:depot) ^ on(crate0:crate,pallet1:pallet) ^ at(hoist2:hoist,distributor1:distributor) ^ at(pallet2:pallet,distributor1:distributor) ^ at(crate1:crate,depot0:depot) ^ at(hoist1:hoist,distributor0:distributor) ^ available(hoist1:hoist) ^ at(crate0:crate,distributor0:distributor) ^ clear(crate1:crate) ^ at(truck0:truck,distributor1:distributor) ^ available(hoist2:hoist) ^ clear(pallet2:pallet) ^ on(crate1:crate,pallet0:pallet) ^ clear(crate0:crate) ^ at(truck1:truck,depot0:depot) ^ available(hoist0:hoist)".split(' ^ ')


pass


formula = LTLfParser()("cost_is_3 -> G(final_cost)")

# Now we need a formula that would reject cost is 1 but accept more than 1 and less than 0
# how to write this LTL fomrula

# cost_is_1 -> !cost_is_0 & !cost_is_2
# cost_is_1 -> !(cost_is_0 | cost_is_2)
# cost_is_1 -> !(cost_is_0 | cost_is_2)
# cost_is_1 -> !(cost_is_0 | cost_is_2)

# We need to mark that this is the final cost of the plan.


pass