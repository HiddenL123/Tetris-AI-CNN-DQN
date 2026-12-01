"""Explicit training rules, not exact emulations of commercial game clients."""
from dataclasses import dataclass, replace

@dataclass(frozen=True)
class Rules:
    name: str = "balanced"
    regular: tuple = (0, 0, 1, 2, 4)
    full_spin: tuple = (0, 2, 4, 6)
    mini_spin: tuple = (0, 0, 1)
    combo: tuple = (0, 0, 1, 1, 2, 2, 3, 4)
    b2b_bonus: int = 1
    perfect_clear: int = 6
    delay: float = 2.0
    receive_cap: int = 8
    block_on_clear: bool = True
    messiness: float = .15

    def __post_init__(self):
        if len(self.regular)!=5 or len(self.full_spin)!=4 or len(self.mini_spin)!=3 or len(self.combo)!=8:
            raise ValueError("Attack tables must have lengths 5, 4, 3 and 8")
        if self.delay < 0 or not 1 <= self.receive_cap <= 22 or not 0 <= self.messiness <= 1:
            raise ValueError("Invalid garbage timing/cap/messiness")
        if any(x < 0 for x in (*self.regular,*self.full_spin,*self.mini_spin,*self.combo,self.b2b_bonus,self.perfect_clear)):
            raise ValueError("Attack amounts cannot be negative")

    def attack(self, lines, spin, combo, b2b, perfect=False):
        if not lines:
            return 0
        table = self.full_spin if spin == "T Full" else self.mini_spin if spin == "T Mini" else self.regular
        base = table[min(lines, len(table)-1)]
        difficult = lines == 4 or spin != "No"
        return (base + (self.b2b_bonus if difficult and b2b else 0)
                + self.combo[min(max(combo, 0), len(self.combo)-1)]
                + (self.perfect_clear if perfect else 0))

    def vector(self):
        # Every varying rule parameter is visible to the policy, independent of profile names.
        return ([x/10 for x in (*self.regular,*self.full_spin,*self.mini_spin,*self.combo)]
                + [self.b2b_bonus/10, self.perfect_clear/10, self.delay/5,
                   self.receive_cap/22, float(self.block_on_clear), self.messiness])

PROFILES = {
    "balanced": Rules(),
    "combo": Rules(name="combo", combo=(0,1,1,2,2,3,4,5), perfect_clear=4, delay=2.5, messiness=.3),
    "pressure": Rules(name="pressure", perfect_clear=5, delay=.75, receive_cap=12,
                      block_on_clear=False, messiness=.05),
}
RULE_FEATURES = len(Rules().vector())

def choose_rules(name, rng, vary=False):
    rule = PROFILES[rng.choice(list(PROFILES)) if name == "mixed" else name]
    if vary:
        rule = replace(rule, delay=rule.delay*rng.uniform(.8,1.2),
                       messiness=min(1., max(0., rule.messiness+rng.uniform(-.05,.05))))
    return rule
