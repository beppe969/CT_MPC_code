"""Measured-state MPC with exact convex and box closures of calibrated ellipsoids."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t

import study
from exact_convex_closure import (
    calibrated_margins, controller_with_supports, maximal_terminal, save_rows, terminal_verification,
)


def simulate(controller, disturbances):
    state = np.array([4.8, .3])
    cost = 0.
    violation = False
    for step, noise in enumerate(disturbances):
        control = controller.solve(state)
        if control is None:
            return step, violation, True, np.nan
        cost += state[0]**2 + .2*state[1]**2 + .05*control**2
        state = study.A @ state + study.B*control + noise
        violation |= bool(study.complete_risk(state, control))
    return len(disturbances), violation, controller.solve(state) is None, cost


def design_controllers(rho):
    (box, box_state, box_input, convex_state, convex_input,
     h_displacement, _, _) = calibrated_margins(study, rho)
    if rho == 0.:
        assert not study.verify(box)['admissible']
        # A scalar interval containing v+K*C_t requires half the projected diameter,
        # even after optimizing its translation v. Row 0 of convex_input is stage 1.
        halfwidths = convex_input[:-1].mean(axis=1)
        j = int(np.argmax(halfwidths))
        assert j + 1 == 14 and halfwidths[j] > .69
        print(f'rho={rho}, stage {j+1}: signed supports {convex_input[j]}, '
              f'necessary actuator half-width {halfwidths[j]:.9f}')
        facets, rhs = maximal_terminal(study, convex_state[-1], convex_state[-2],
                                       convex_input[-2], h_displacement)
        controllers = {}
    else:
        assert study.verify(box)['admissible']
        facets, rhs, _ = study.terminal(box)
        controllers = {'box': controller_with_supports(study, box, box_state, box_input, facets, rhs)}
    residual = terminal_verification(study, facets, rhs, convex_state, convex_input, h_displacement)
    assert residual is not None and residual <= 1e-8
    controllers['convex'] = controller_with_supports(study, box, convex_state, convex_input, facets, rhs)
    return controllers


def report_saving(label, larger, smaller):
    difference = (larger - smaller).dropna()
    half = t.ppf(.975, len(difference)-1) * difference.std() / np.sqrt(len(difference))
    mean = difference.mean()
    print(f'{label}: {len(difference)} matched completed missions, saving {mean:.6f}, '
          f'95% paired t interval [{mean-half:.6f}, {mean+half:.6f}]')


def main():
    here = Path(__file__).resolve().parent
    rows = []
    for rho in (0., .85):
        controllers = design_controllers(rho)
        for rep in range(study.NROLL):
            disturbances = study.disturbances(1, study.T, rho, 9000 + rep)[0]
            for name, controller in controllers.items():
                steps, violation, solve_failure, cost = simulate(controller, disturbances)
                rows.append(dict(rho=rho, rep=rep, method=name, steps=steps, violation=int(violation),
                                 solve_failure=int(solve_failure), cost=cost))
    save_rows(study.ROOT/'convex_closed_loop.csv', rows)
    results = pd.DataFrame(rows)
    for (rho, method), group in results.groupby(['rho', 'method']):
        failures = group.violation.astype(bool) | group.solve_failure.astype(bool)
        print(f'rho={rho}, {method}: {int(failures.sum())} failed, mean cost {group.cost.mean():.6f}')
    matched = results[results.rho == .85].pivot(index='rep', columns='method', values='cost')
    archived = pd.read_csv(study.ROOT/'rollouts.csv').pivot(index='rep', columns='method', values='cost')
    np.testing.assert_array_equal(matched.index, archived.index)
    np.testing.assert_allclose(matched.box, archived.ell_pac, rtol=0., atol=1e-6)
    report_saving('convex vs. box', matched.box, matched.convex)
    for forecasts, method in ((1, 'native_pac'), (8, 'native_pac_8')):
        report_saving(f'mission calibration, measured vs. indirect ({forecasts} forecasts)',
                      archived[method], archived.mission_fit)


if __name__ == '__main__':
    main()
