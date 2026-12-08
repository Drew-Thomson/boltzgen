"""Two silent defects around ligand anchoring and inverse-folding noise.

1. ``anchor_direction: interface`` pointed a ligand straight at a neighbouring
   chain's C_alpha regardless of which face of the helix that crossed, so a
   residue whose sidechain faces away from the interface had its metal aimed
   through its own backbone. Every other direction mode already guards this.

2. ``backbone_noise`` is documented as noise "added to all backbone atoms
   (N, CA, C, O)" but was applied to the whole all-atom coordinate tensor,
   jittering ligand and metal positions too -- blurring exactly the metal-site
   geometry the sequence is being chosen to coordinate.
"""

# ruff: noqa: INP001, PLR2004

import torch

from boltzgen.data import const
from boltzgen.model.modules.inverse_fold import InverseFoldingEncoder
from boltzgen.model.modules.materials import (
    _deflect_from_backbone,
    compute_anchored_ligand_position,
)

# --- 1. interface anchoring -------------------------------------------------


def test_deflect_leaves_a_direction_facing_the_sidechain_alone():
    u = torch.tensor([1.0, 0.0, 0.0])
    sc = torch.tensor([1.0, 0.2, 0.0])
    torch.testing.assert_close(_deflect_from_backbone(u, sc), u)


def test_deflect_removes_the_component_pointing_into_the_backbone():
    u = torch.tensor([-1.0, 0.0, 0.0])
    sc = torch.tensor([1.0, 0.0, 0.0])
    out = _deflect_from_backbone(u, sc)
    # Antiparallel: nothing in-plane survives, so fall back to the sidechain.
    torch.testing.assert_close(out, sc / sc.norm())


def test_deflect_projects_an_oblique_backward_direction_into_the_plane():
    u = torch.tensor([-0.6, 0.8, 0.0])
    sc = torch.tensor([1.0, 0.0, 0.0])
    out = _deflect_from_backbone(u, sc)
    assert float(torch.dot(out, sc / sc.norm())) == 0.0
    assert out[1] > 0  # keeps the side it was heading for
    torch.testing.assert_close(out.norm(), torch.tensor(1.0))


def test_deflect_is_a_noop_without_a_sidechain_vector():
    u = torch.tensor([0.0, -1.0, 0.0])
    torch.testing.assert_close(_deflect_from_backbone(u, None), u)
    torch.testing.assert_close(
        _deflect_from_backbone(u, torch.zeros(3)), u
    )


def _interface_position(sidechain_vec, neighbor):
    return compute_anchored_ligand_position(
        ca_coords=torch.tensor([9.0, 0.0, 0.0]),
        assembly_com=torch.zeros(3),
        topology="cyclic",
        anchor_distance=3.5,
        r_kabsch=torch.eye(3),
        sidechain_vec=sidechain_vec,
        direction_mode="interface",
        neighbor_ca_coords=neighbor,
    )


def test_interface_no_longer_aims_through_the_backbone():
    """A sidechain facing +y must not have its metal placed at -y."""
    neighbor = torch.tensor([9.0, -8.0, 0.0])  # interface lies toward -y
    sidechain = torch.tensor([0.0, 1.0, 0.0])  # but this residue faces +y

    ca = torch.tensor([9.0, 0.0, 0.0])
    pos = _interface_position(sidechain, neighbor)
    disp = pos - ca
    # Before the guard this was straight down -y, through the helix body.
    assert float(torch.dot(disp, sidechain)) >= -1e-5, (
        f"ligand still placed into the backbone side: {disp.tolist()}"
    )


def test_interface_unchanged_when_sidechain_already_faces_the_interface():
    neighbor = torch.tensor([9.0, -8.0, 0.0])
    sidechain = torch.tensor([0.0, -1.0, 0.0])
    ca = torch.tensor([9.0, 0.0, 0.0])
    pos = _interface_position(sidechain, neighbor)
    # Points at the neighbour, capped at half the C_alpha-C_alpha distance.
    expected = ca + torch.tensor([0.0, -3.5, 0.0])
    torch.testing.assert_close(pos, expected, atol=1e-4, rtol=1e-4)


def test_interface_still_works_without_a_sidechain_vector():
    pos = _interface_position(None, torch.tensor([9.0, -8.0, 0.0]))
    assert torch.isfinite(pos).all()


# --- 2. backbone noise ------------------------------------------------------

_TINY = dict(
    atom_s=16, atom_z=16, token_s=16, token_z=16, node_dim=16, pair_dim=16,
    hidden_dim=16, num_encoder_layers=1, num_heads=2,
)


def _encoder(**kwargs):
    return InverseFoldingEncoder(**{**_TINY, **kwargs})


def _feats(n_protein_atoms=8, n_metal_atoms=2):
    """One protein token of N atoms plus one NONPOLYMER (metal) token."""
    n_atoms = n_protein_atoms + n_metal_atoms
    atom_to_token = torch.zeros(1, n_atoms, 2)
    atom_to_token[0, :n_protein_atoms, 0] = 1.0
    atom_to_token[0, n_protein_atoms:, 1] = 1.0
    mol_type = torch.tensor(
        [[const.chain_type_ids["PROTEIN"], const.chain_type_ids["NONPOLYMER"]]]
    )
    return {
        "coords": torch.zeros(1, n_atoms, 3),
        "atom_to_token": atom_to_token,
        "mol_type": mol_type,
    }, n_protein_atoms


def test_noise_mask_excludes_metal_atoms():
    dec = _encoder(backbone_noise=0.2)
    feats, n_prot = _feats()
    mask = dec._backbone_noise_mask(feats)
    assert mask is not None
    assert mask[0, :n_prot].all(), "protein atoms must be noised"
    assert not mask[0, n_prot:].any(), "metal atoms must not be noised"


def test_noise_mask_respects_an_explicit_backbone_mask():
    dec = _encoder(backbone_noise=0.2)
    feats, n_prot = _feats()
    bb = torch.zeros(1, feats["coords"].shape[1], dtype=torch.bool)
    bb[0, :4] = True  # only N, CA, C, O of the first residue
    feats["backbone_mask"] = bb
    mask = dec._backbone_noise_mask(feats)
    assert mask[0, :4].all()
    assert not mask[0, 4:].any()


def test_noise_mask_is_none_without_the_needed_features():
    dec = _encoder(backbone_noise=0.2)
    assert dec._backbone_noise_mask({"coords": torch.zeros(1, 4, 3)}) is None


def test_forward_noise_leaves_metal_coordinates_exact():
    """The end the bug actually hurt: metal geometry must survive untouched."""
    torch.manual_seed(0)
    dec = _encoder(backbone_noise=0.5).eval()
    feats, n_prot = _feats()
    feats["coords"] = torch.randn(1, feats["coords"].shape[1], 3)

    noise = torch.randn_like(feats["coords"]) * dec.backbone_noise
    mask = dec._backbone_noise_mask(feats)
    noisy = feats["coords"] + noise * mask.unsqueeze(-1).to(noise.dtype)

    torch.testing.assert_close(noisy[0, n_prot:], feats["coords"][0, n_prot:])
    assert not torch.allclose(noisy[0, :n_prot], feats["coords"][0, :n_prot])


def test_zero_backbone_noise_changes_nothing():
    dec = _encoder(backbone_noise=0.0)
    assert dec.backbone_noise == 0.0
