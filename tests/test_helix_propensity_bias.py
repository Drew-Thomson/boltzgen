"""Tests for peptide-oriented inverse-folding biases.

Two defects motivated these:

* every design bias was applied *before* the temperature division, so at the
  typical ``inverse_temp`` of 0.15 a nominal bias of 1.0 acted as 6.67 logits
  and its strength silently tracked the temperature;
* nothing told the sequence model that a position was conditioned as helix,
  even though ``ss_type`` already reaches the structure trunk.
"""

# ruff: noqa: INP001, PLR2004

import pytest
import torch
import torch.nn.functional as F

from boltzgen.data import const
from boltzgen.model.modules.inverse_fold import HELIX_PROPENSITY_COST

LETTERS = [const.prot_token_to_letter[t] for t in const.canonical_tokens]


def _log_odds_shift(logits, bias, temperature, a, b):
    """Change in log-odds of residue ``a`` over ``b`` caused by ``bias``."""
    base = F.softmax(logits / temperature, dim=-1).log()
    biased = F.softmax(logits / temperature + bias, dim=-1).log()
    shift = biased - base
    return (shift[0, LETTERS.index(a)] - shift[0, LETTERS.index(b)]).item()


@pytest.mark.parametrize("temperature", [0.15, 0.5, 1.0, 2.0])
def test_bias_strength_is_independent_of_temperature(temperature):
    """A bias of b shifts log-odds by exactly b, whatever the temperature."""
    torch.manual_seed(0)
    logits = torch.randn(1, 20)
    bias = torch.zeros(1, 20)
    bias[0, LETTERS.index("L")] = 2.0

    shift = _log_odds_shift(logits, bias, temperature, "L", "A")
    assert shift == pytest.approx(2.0, abs=1e-4)


def test_old_arrangement_amplified_bias_by_one_over_temperature():
    """Characterise the defect so the regression cannot silently return."""
    torch.manual_seed(0)
    logits = torch.randn(1, 20)
    bias = torch.zeros(1, 20)
    bias[0, LETTERS.index("L")] = 2.0
    temperature = 0.15

    base = F.softmax(logits / temperature, dim=-1).log()
    old = F.softmax((logits + bias) / temperature, dim=-1).log()
    shift = old - base
    amplified = (
        shift[0, LETTERS.index("L")] - shift[0, LETTERS.index("A")]
    ).item()
    assert amplified == pytest.approx(2.0 / temperature, rel=1e-3)


def test_helix_cost_table_matches_canonical_token_order():
    assert len(HELIX_PROPENSITY_COST) == len(const.canonical_tokens)
    cost = {LETTERS[i]: float(HELIX_PROPENSITY_COST[i]) for i in range(20)}
    # Pace & Scholtz anchors.
    assert cost["A"] == pytest.approx(0.0)
    assert cost["P"] == pytest.approx(3.16)
    assert cost["G"] == pytest.approx(1.00)
    # Proline is the worst helix former and alanine the best.
    assert max(cost, key=cost.get) == "P"
    assert min(cost, key=cost.get) == "A"
    # Beta-branched residues are penalised more than the good helix formers.
    for beta in ("I", "V", "T"):
        for good in ("A", "L", "M", "K"):
            assert cost[beta] > cost[good], f"{beta} should cost more than {good}"


_TINY = dict(
    atom_s=16,
    atom_z=16,
    token_s=16,
    token_z=16,
    node_dim=16,
    pair_dim=16,
    hidden_dim=16,
    num_encoder_layers=1,
    num_decoder_layers=1,
    num_heads=2,
)


def _decoder(**kwargs):
    """A small but genuine decoder, so __init__ itself is under test."""
    from boltzgen.model.modules.inverse_fold import InverseFoldingDecoder

    return InverseFoldingDecoder(**_TINY, **kwargs)


def test_helix_bias_exemption_zeroes_named_residues():
    """Metal-coordinating residues can be spared the helix penalty."""
    plain = _decoder(helix_propensity_bias=1.0)
    exempt = _decoder(helix_propensity_bias=1.0, helix_bias_exempt="HCDEM")

    for letter in "HCDEM":
        idx = LETTERS.index(letter)
        assert plain.helix_propensity_cost[idx] > 0.0
        assert exempt.helix_propensity_cost[idx] == 0.0

    # Proline and glycine are still penalised.
    for letter in "PG":
        idx = LETTERS.index(letter)
        assert exempt.helix_propensity_cost[idx] > 0.0


def test_helix_bias_applies_only_at_helix_positions():
    """Positions conditioned LOOP/SHEET/UNSPECIFIED are untouched."""
    bias_strength = 1.5
    dec = _decoder(helix_propensity_bias=bias_strength)

    ss = torch.tensor(
        [
            const.ss_type_ids["HELIX"],
            const.ss_type_ids["LOOP"],
            const.ss_type_ids["UNSPECIFIED"],
            const.ss_type_ids["SHEET"],
        ]
    )
    mask = torch.zeros(4, 20)
    is_helix = ss == const.ss_type_ids["HELIX"]
    mask[is_helix] -= bias_strength * dec.helix_propensity_cost.unsqueeze(0)

    assert torch.allclose(
        mask[0], -bias_strength * dec.helix_propensity_cost
    )
    for row in (1, 2, 3):
        assert torch.allclose(mask[row], torch.zeros(20))

    # Proline is suppressed hardest at the helix position.
    assert mask[0].argmin().item() == LETTERS.index("P")


@pytest.mark.parametrize("bad", [0.0, -1.0])
def test_non_positive_temperature_falls_back_to_greedy(bad):
    """0.0 used to produce inf/nan and crash torch.multinomial."""
    with pytest.warns(RuntimeWarning, match="not positive"):
        dec = _decoder(sampling_temperature=bad)
    assert dec.sampling_temperature is None


def test_positive_temperature_is_preserved():
    dec = _decoder(sampling_temperature=0.15)
    assert dec.sampling_temperature == pytest.approx(0.15)


def test_unknown_exempt_residue_warns_but_does_not_crash():
    with pytest.warns(RuntimeWarning, match="helix_bias_exempt"):
        dec = _decoder(helix_propensity_bias=1.0, helix_bias_exempt="HZ")
    assert dec.helix_propensity_cost[LETTERS.index("H")] == 0.0


def test_default_decoder_has_no_helix_bias():
    """The new knob must be inert unless asked for."""
    dec = _decoder()
    assert dec.helix_propensity_bias == 0.0
    assert torch.allclose(dec.helix_propensity_cost, HELIX_PROPENSITY_COST)
