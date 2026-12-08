"""The free-cysteine metric selected padding tokens, not cysteines.

``argmax(res_type) == const.token_ids["CYS"] & feat["design_mask"]`` parses as
``argmax(res_type) == (6 & design_mask)``, because ``&`` binds tighter than
``==``. ``6 & 1`` and ``6 & 0`` are both ``0``, so the expression reduced to
``argmax(res_type) == 0`` -- the ``<pad>`` token -- for every residue, and the
design mask was never applied. The metric is latent because ``free_cys``
defaults off, but it is exactly the metric one would enable for a thiolate
metal site.
"""

# ruff: noqa: INP001, PLR2004

import torch

from boltzgen.data import const
from boltzgen.task.analyze.analyze import designed_cysteine_mask


def _feat(tokens, design, pad=None):
    """One-hot ``res_type`` from a list of token ids."""
    n_vocab = max(max(tokens) + 1, const.token_ids["CYS"] + 1)
    res_type = torch.zeros(len(tokens), n_vocab)
    for i, t in enumerate(tokens):
        res_type[i, t] = 1.0
    return {
        "res_type": res_type,
        "design_mask": torch.tensor(design, dtype=torch.bool),
        "token_pad_mask": torch.tensor(
            [True] * len(tokens) if pad is None else pad, dtype=torch.bool
        ),
    }


CYS = const.token_ids["CYS"]
ALA = const.token_ids["ALA"]


def test_selects_designed_cysteines():
    feat = _feat([CYS, ALA, CYS, ALA], [1, 1, 1, 1])
    assert designed_cysteine_mask(feat).tolist() == [True, False, True, False]


def test_excludes_cysteines_outside_the_design_mask():
    feat = _feat([CYS, CYS], [1, 0])
    assert designed_cysteine_mask(feat).tolist() == [True, False]


def test_excludes_padding():
    feat = _feat([CYS, CYS], [1, 1], pad=[True, False])
    assert designed_cysteine_mask(feat).tolist() == [True, False]


def test_does_not_select_the_pad_token():
    """The precise failure of the original expression."""
    pad_token = 0
    assert pad_token != CYS
    feat = _feat([pad_token, pad_token, CYS], [1, 1, 1])
    mask = designed_cysteine_mask(feat)
    assert mask.tolist() == [False, False, True]


def test_matches_the_buggy_expression_only_by_accident_never():
    """The old and new expressions must genuinely disagree."""
    tokens = [CYS, ALA, CYS]
    feat = _feat(tokens, [1, 1, 0])
    argmax = torch.argmax(feat["res_type"], dim=-1)
    buggy = argmax == (CYS & feat["design_mask"].int())
    correct = designed_cysteine_mask(feat)
    assert buggy.tolist() != correct.tolist()
    assert not buggy.any(), "the old expression found no cysteine at all"


def test_no_cysteines_gives_an_empty_mask():
    feat = _feat([ALA, ALA], [1, 1])
    assert not designed_cysteine_mask(feat).any()
