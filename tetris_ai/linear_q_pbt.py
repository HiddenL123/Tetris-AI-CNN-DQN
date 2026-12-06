"""Rank-based 3/2/1 allocation for the experimental linear-Q population."""

RATES = (1e-4, 3e-4, 1e-3)
INITIAL_RATE = 3e-4
DESCENDANTS = (3, 2, 1)


def allocation(champions, generation=0):
    if len(champions) != len(DESCENDANTS):
        raise ValueError("Exactly three ranked champions are required")
    if generation < 0:
        raise ValueError("Generation must be non-negative")
    result = []
    for rank, (champion, count) in enumerate(zip(champions, DESCENDANTS), 1):
        rate = champion["rate"]
        if rate not in RATES:
            raise ValueError("Champion learning rate is outside the calibrated range")
        alternatives = [candidate for candidate in RATES if candidate != rate]
        if generation % 2:
            alternatives.reverse()
        for copy_index in range(count):
            result.append({
                "slot": len(result) + 1,
                "rank": rank,
                "champion": champion,
                "rate": rate if copy_index == 0 else alternatives[copy_index - 1],
            })
    return result
