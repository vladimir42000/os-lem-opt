"""Studio contract: OPT samples numbers and scores results; it owns no acoustics.

The caller compiles each graph and runs the same kernel/display adapter used by
Studio. Search is deterministic, bounded and deliberately has no topology edits.
"""
import math
import random


def finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def candidate_plan(bounds, budget=48, seed=17):
    if not isinstance(budget, int) or not 4 <= budget <= 256:
        raise ValueError('Budget must be 4–256 evaluations after baseline.')
    if not 1 <= len(bounds) <= 4 or len({b['id'] for b in bounds}) != len(bounds):
        raise ValueError('Choose one to four distinct geometry parameters.')
    for b in bounds:
        lo, hi, base = b['min'], b['max'], b['value']
        if not all(finite(v) for v in (lo, hi, base)) or not 0 <= lo < hi or not lo <= base <= hi:
            raise ValueError('Finite nonnegative bounds must contain the current value.')
    # Stratified samples cover each selected interval, followed by greedy ranking
    # of evaluated candidates. No promise of a global or local optimum.
    rng = random.Random(seed)
    columns = []
    for b in bounds:
        column = [b['min'] + (b['max']-b['min'])*(i+rng.random())/budget for i in range(budget)]
        rng.shuffle(column)
        columns.append(column)
    return [{b['id']: columns[j][i] for j, b in enumerate(bounds)} for i in range(budget)]


def evaluate(data, objective, volume_l):
    low, high, target, max_volume, max_excursion = (
        objective[k] for k in ('low_hz', 'high_hz', 'target_db', 'max_volume_l', 'max_excursion_mm'))
    if not all(finite(v) for v in (low, high, target, max_volume, max_excursion, volume_l)) or not (
            0 < low < high and max_volume > 0 and max_excursion > 0 and volume_l > 0):
        raise ValueError('Invalid frequency range, target or limits.')
    grid = data['frequencies_hz']
    if len(grid) < 3 or not all(finite(v) and v > 0 for v in grid) or any(b <= a for a,b in zip(grid,grid[1:])):
        raise ValueError('Invalid frequency grid.')
    if low < grid[0] or high > grid[-1]:
        raise ValueError('Target band must be inside the simulation sweep.')
    def complete(values):
        return isinstance(values, list) and len(values) == len(grid) and all(finite(v) for v in values)
    # Deliberately identical priority to Studio selectSplSeries.
    spl = next((data['series'][key] for key in ('spl_sum','spl_front','spl')
                if complete(data['series'].get(key))), None)
    excursion = data['properties'].get('cone_excursion_mm')
    if spl is None or not complete(excursion):
        raise ValueError('Complete displayed SPL and cone excursion are required; cannot score missing output.')
    band = [i for i,f in enumerate(grid) if low <= f <= high]
    if len(band) < 3:
        raise ValueError('Target band needs at least three frequency points.')
    # Log-frequency weighted RMS is stable against density changes in the grid.
    weighted = weight = 0.0
    for i,j in zip(band,band[1:]):
        w = math.log(grid[j]/grid[i])
        weighted += w*((spl[i]-target)**2+(spl[j]-target)**2)/2
        weight += w
    rms = math.sqrt(weighted/weight)
    peak_excursion = max(abs(v) for v in excursion)
    violations = []
    if volume_l > max_volume: violations.append('volume')
    if peak_excursion > max_excursion: violations.append('excursion')
    delay = data['properties'].get('group_delay_ms')
    # Report timing only where pressure is no more than 30 dB below target.
    delays = [delay[i] for i in band if spl[i] >= target-30] if complete(delay) else []
    return {'score': rms, 'feasible': not violations, 'violations': violations,
            'volume_l': volume_l, 'peak_excursion_mm': peak_excursion,
            'ripple_db': max(spl[i] for i in band)-min(spl[i] for i in band),
            'peak_group_delay_ms': max(delays) if delays else None,
            'target_db': target}
