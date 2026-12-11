"""The simplest pooled model: a single, shared confusion matrix for the
whole crowd (no per-annotator structure at all)."""

from __future__ import annotations

from typing import ClassVar

from pyrater.models._stan_backed import StanBackedModel
from pyrater.models.base import PyRaterModel


@PyRaterModel.register("multinomial")
class MultinomialModel(StanBackedModel):
    stan_file: ClassVar[str] = "Multinomial.stan"
    requires_annotator_dim: ClassVar[bool] = False
    class_indexed_params: ClassVar[dict[str, int]] = {
        "pi": 0,
        "zeta": 0,
        "log_pi": 0,
        "log_zeta": 0,
        "log_q_c": 1,
        "q_z": 1,
    }
    class_valued_params: ClassVar[tuple[str, ...]] = ("z_rep",)
    # Not touched by a relabelling: per-item log-likelihoods, and the replicated
    # vote histogram, which is indexed by the *observed* class.
    class_invariant_params: ClassVar[frozenset[str]] = frozenset({"log_lik", "rep_vote_hist"})
