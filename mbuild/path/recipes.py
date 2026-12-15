"""Recipes that compose mbuild.path.hard_sphere_random_walk calls."""

import logging

import numpy as np

from mbuild.path.bias import Rosenbluth
from mbuild.path.build import Path, hard_sphere_random_walk
from mbuild.path.termination import DeadEnd, NumSites, Termination, Terminator

logger = logging.getLogger(__name__)


def rosenbluth_walk(
    path=None,
    bead_name="_A",
    bond_length=0.15,
    radius=0.1,
    rw_angles=None,
    termination=None,
    volume_constraint=None,
    include_compound=None,
    connectivity="linear",
    initial_point=None,
    n_candidates=10,
    seed=42,
    trial_batch_size=20,
    tolerance=1e-5,
    chunk_size=512,
):
    """Grow candidate walks and keep one, chosen with probability proportional to its Rosenbluth weight.

    Candidates are grown into `path` one at a time and removed, then the chosen
    candidate is regrown from its seed. If every candidate hits a dead end,
    `path` is returned unchanged. Parameters other than `n_candidates` are
    passed to each mbuild.path.hard_sphere_random_walk call.

    Parameters
    ----------
    path : mbuild.path.Path, optional
        The Path to add the walk to. Defaults to a new, empty Path.
    bead_name : str or mbuild.path.BeadNamer, default '_A'
        Name(s) to assign to beads. Only the kept walk advances a BeadNamer.
    bond_length : float, default 0.15 nm
        Fixed bond length between 2 coordinates.
    radius : float, default 0.1 nm
        Radius of sites used in checking for overlaps.
    rw_angles : tuple or dict or np.array or AnglesSampler, default None
        Set the angle sampling method, see hard_sphere_random_walk.
    termination : int, Terminator, list of Terminator or Termination, required
        Termination condition for each walk. A `DeadEnd` safeguard is added.
    volume_constraint : mbuild.path.constraints.Constraint, optional
        Used to reject moves which are outside of the volume constraint.
    include_compound : mbuild.compound.Compound, default None
        Compound whose coordinates are included when checking for overlaps.
    connectivity : str, default "linear"
        Bond graph connectivity of the walk, see hard_sphere_random_walk.
    initial_point : array-like or int, optional
        Coordinate or site index of the walk's first site.
    n_candidates : int, default 10
        Number of candidate walks to grow.
    seed : int, default 42
        Random seed.
    trial_batch_size : int, default 20
        The number of trial moves to attempt in parallel for each step.
    tolerance : float, default 1e-5
        Tolerance used for rounding and checking for overlaps.
    chunk_size : int, default 512
        Size of coordinate chunks to allocate.

    Returns
    -------
    path : mbuild.path.Path
    log_weights : np.ndarray (n_candidates,)
        Log Rosenbluth weight of each candidate, -inf for dead ends.
    """
    if path is None:
        path = Path()
    if isinstance(termination, int):
        terminators = [NumSites(termination)]
    elif isinstance(termination, Terminator):
        terminators = [termination]
    elif isinstance(termination, Termination):
        terminators = list(termination.terminators)
    elif isinstance(termination, (tuple, list)):
        terminators = list(termination)
    else:
        raise TypeError(f"Bad input {termination=} to rosenbluth_walk")
    bias = Rosenbluth()
    termination = Termination(terminators + [DeadEnd(bias)])

    def walk(walk_seed, walk_bead_name):
        hard_sphere_random_walk(
            path=path,
            bead_name=walk_bead_name,
            bond_length=bond_length,
            radius=radius,
            rw_angles=rw_angles,
            termination=termination,
            volume_constraint=volume_constraint,
            bias=bias,
            include_compound=include_compound,
            connectivity=connectivity,
            initial_point=initial_point,
            seed=int(walk_seed),
            trial_batch_size=trial_batch_size,
            tolerance=tolerance,
            chunk_size=chunk_size,
        )

    rng = np.random.default_rng(seed + len(path))
    seeds = rng.integers(np.iinfo(np.int32).max, size=n_candidates)
    log_weights = np.full(n_candidates, -np.inf)
    n_sites = len(path)
    for i, candidate_seed in enumerate(seeds):
        # Bead names do not change coordinates or weights, so candidates skip the namer
        walk(candidate_seed, "_A")
        if len(path) > n_sites:
            log_weights[i] = bias.log_weight
            path.remove_nodes(range(n_sites, len(path)))

    if np.all(np.isneginf(log_weights)):
        logger.warning("All Rosenbluth candidates hit a dead end.")
        return path, log_weights
    weights = np.exp(log_weights - log_weights.max())
    pick = rng.choice(n_candidates, p=weights / weights.sum())
    walk(seeds[pick], bead_name)
    return path, log_weights
