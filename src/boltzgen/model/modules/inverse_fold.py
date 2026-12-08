from typing import Dict, Tuple, List, Optional
import warnings

import torch
from torch import Tensor, nn
from torch.nn.functional import one_hot

from boltzgen.data import const

# Replace torch_scatter with native PyTorch implementation
from boltzgen.model.modules.scatter_utils import scatter_sum, scatter_softmax
import torch.nn.functional as F

# Natural proteome background frequencies, ordered as const.canonical_tokens:
# ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET PHE PRO SER THR TRP TYR VAL
BG_FREQ = torch.tensor(
    [
        0.0825, 0.0553, 0.0406, 0.0545, 0.0137, 0.0393, 0.0675, 0.0707, 0.0227, 0.0596,
        0.0966, 0.0584, 0.0242, 0.0386, 0.0470, 0.0656, 0.0534, 0.0108, 0.0292, 0.0687,
    ],
    dtype=torch.float32,
)


# Pace & Scholtz (1998) experimental helix propensities, kcal/mol, relative to
# alanine. Higher means a worse helix former: Pro (3.16) breaks helices, Gly
# (1.00) is strongly destabilising, and the beta-branched residues (Ile, Thr,
# Val) sit well above Ala/Leu/Arg/Met/Lys/Gln/Glu.
# Ordered as const.canonical_tokens:
# ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET PHE PRO SER THR TRP TYR VAL
HELIX_PROPENSITY_COST = torch.tensor(
    [
        0.00, 0.21, 0.65, 0.69, 0.68, 0.39, 0.40, 1.00, 0.61, 0.41,
        0.21, 0.26, 0.24, 0.54, 3.16, 0.50, 0.66, 0.49, 0.53, 0.61,
    ],
    dtype=torch.float32,
)


def get_anti_correlation_weights(mode: str = "exact") -> Tensor:
    r"""Compute substitution penalty weights matrix for cross-partner anti-correlation.

    Parameters
    ----------
    mode : str, default="exact"
        Penalty weighting scheme.
        - "exact": Identity matrix (only the exact chosen residue is penalized).
        - "blosum62": BLOSUM62 similarity-scaled penalty:
          $$W_{a, b} = \max\left(0, \frac{\text{BLOSUM62}(a, b)}{\text{BLOSUM62}(a, a)}\right)$$

    Returns
    -------
    Tensor
        Normalized penalty weight matrix of shape (20, 20).
    """
    num_tokens = len(const.canonical_tokens)
    if mode == "blosum62":
        try:
            import numpy as np
            from Bio.Align import substitution_matrices

            matrix = substitution_matrices.load("BLOSUM62")
            letters = [const.prot_token_to_letter[t] for t in const.canonical_tokens]
            weights = np.zeros((num_tokens, num_tokens), dtype=np.float32)
            for i, a in enumerate(letters):
                diag = float(matrix[a, a])
                for j, b in enumerate(letters):
                    val = float(matrix[a, b])
                    weights[i, j] = max(0.0, val / diag)
            return torch.from_numpy(weights)
        except Exception as exc:
            warnings.warn(
                f"Failed to load BLOSUM62 substitution matrix ({exc}); falling back to 'exact' anti-correlation weights.",
                RuntimeWarning,
                stacklevel=2,
            )
    return torch.eye(num_tokens, dtype=torch.float32)




class GaussianSmearing(torch.nn.Module):
    # used to embed the edge distances
    def __init__(self, start=0.0, stop=5.0, num_gaussians=50):
        super().__init__()
        offset = torch.linspace(start, stop, num_gaussians)
        self.coeff = -0.5 / (offset[1] - offset[0]).item() ** 2
        self.register_buffer("offset", offset)

    def forward(self, dist):
        dist = (dist.unsqueeze(-1) - self.offset.view(1, 1, -1)).flatten(start_dim=1)
        return torch.exp(self.coeff * torch.pow(dist, 2))


def softmax_dropout(
    attn_weight: Tensor, softmax_dropout: float, dst_idx: Tensor = None
):
    for _ in range(10):
        dropout_mask = torch.rand_like(attn_weight) < softmax_dropout
        not_all_drop_mask = scatter_sum(~dropout_mask, index=dst_idx, dim=0)
        if not_all_drop_mask.all():
            attn_weight = attn_weight.masked_fill(dropout_mask, -float("inf"))
            return attn_weight
    raise RuntimeError(
        "Softmax dropout failed to keep at least one edge for each node after 10 attempts."
    )


def build_constraint_logit_mask(
    num_nodes: int,
    aa_constraint_mask: Optional[Tensor],
    inverse_fold_restriction: list[str],
    canonical_tokens: list[str],
    inf: float,
    device: torch.device,
) -> Tensor:
    """Build per-position inverse-folding logit mask."""
    num_aa = len(canonical_tokens)
    bias = torch.zeros(num_nodes, num_aa, dtype=torch.float32, device=device)

    if aa_constraint_mask is not None:
        expected_shape = (num_nodes, num_aa)
        if aa_constraint_mask.shape == expected_shape:
            custom_mask = aa_constraint_mask.to(device=device, dtype=torch.float32)
            bias = custom_mask.clone()
            # 1.0 is the legacy binary sentinel for hard-blocked AAs; <= -1e5 is the
            # explicit hard-block sentinel when soft logit weights are also present.
            hard_blocked = (custom_mask == 1.0) | (custom_mask <= -1e5)
            bias[hard_blocked] = -inf
        else:
            warnings.warn(
                f"Ignoring aa_constraint_mask with unexpected shape {tuple(aa_constraint_mask.shape)}; "
                f"expected {expected_shape}.",
                RuntimeWarning,
                stacklevel=2,
            )

    global_blocked = torch.zeros(num_aa, dtype=torch.bool, device=device)
    for res_type in inverse_fold_restriction:
        global_blocked[canonical_tokens.index(res_type)] = True
        
    bias[:, global_blocked] = -inf
    
    # Only hard-blocked entries (<= -inf/2) count as unavailable; negative soft logit
    # weights remain valid amino acid candidates.
    still_all_blocked = (bias <= -inf * 0.5).all(dim=1)
    if still_all_blocked.any():
        blocked_positions = torch.where(still_all_blocked)[0].tolist()
        raise ValueError(
            f"Inverse folding has no valid amino acids at token positions "
            f"{blocked_positions} after applying global restrictions."
        )

    return bias


class MLPAttnGNN(nn.Module):
    def __init__(
        self,
        node_dim: int,
        pair_dim: int,
        hidden_dim: int,
        dropout: float,
        softmax_dropout: float,
        transformation_scale_factor: float,
        num_heads: int = 4,
    ):
        super().__init__()
        self.node_dim = node_dim
        self.pair_dim = pair_dim
        self.hidden_dim = hidden_dim
        self.dropout = dropout
        self.softmax_dropout = softmax_dropout
        self.transformation_scale_factor = transformation_scale_factor
        self.num_heads = num_heads

        self.attn_weight_mlp = nn.Sequential(
            nn.Linear(self.node_dim * 2 + self.pair_dim, self.hidden_dim),
            nn.GELU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.GELU(),
            nn.Linear(self.hidden_dim, num_heads),
        )

        self.attn_value_mlp = nn.Sequential(
            nn.Linear(self.node_dim + self.pair_dim, self.hidden_dim),
            nn.GELU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.GELU(),
            nn.Linear(self.hidden_dim, self.node_dim),
        )

        self.attn_output_linear = nn.Sequential(
            nn.Linear(self.hidden_dim * self.num_heads, self.node_dim),
            nn.Dropout(self.dropout),
            nn.SyncBatchNorm(self.node_dim),
        )

        self.attn_FFN = nn.Sequential(
            nn.Linear(self.node_dim, self.hidden_dim),
            nn.GELU(),
            nn.Linear(self.hidden_dim, self.node_dim),
            nn.Dropout(self.dropout),
            nn.SyncBatchNorm(self.node_dim),
        )

        self.edge_FFN = nn.Sequential(
            nn.Linear(self.node_dim * 2 + self.pair_dim, self.hidden_dim),
            nn.GELU(),
            nn.Linear(self.hidden_dim, self.pair_dim),
            nn.Dropout(self.dropout),
            nn.SyncBatchNorm(self.pair_dim),
        )

    def forward(self, s, z, edge_idx):
        src_idx, dst_idx = edge_idx[0], edge_idx[1]

        z = z + self.edge_FFN(torch.cat([s[src_idx], s[dst_idx], z], dim=1))

        attn_weight = self.attn_weight_mlp(
            torch.cat([s[dst_idx], s[src_idx], z], dim=1)
        )
        attn_value = self.attn_value_mlp(torch.cat([s[src_idx], z], dim=1))

        if self.training & (self.softmax_dropout > 0):
            attn_weight = softmax_dropout(
                attn_weight, softmax_dropout=self.softmax_dropout, dst_idx=dst_idx
            )

        attn_weight = scatter_softmax(attn_weight, index=dst_idx, dim=0)
        attn_output = attn_weight.unsqueeze(-1) * attn_value.unsqueeze(1)
        attn_output = scatter_sum(attn_output, index=dst_idx, dim=0).flatten(
            start_dim=1
        )

        s = s + self.attn_output_linear(attn_output)
        s = s + self.attn_FFN(s)

        return s, z


class MLPAttnGNNDecoder(nn.Module):
    def __init__(
        self,
        node_dim: int,
        pair_dim: int,
        hidden_dim: int,
        dropout: float,
        softmax_dropout: float,
        transformation_scale_factor: float,
        num_heads: int = 4,
    ):
        super().__init__()
        self.node_dim = node_dim
        self.pair_dim = pair_dim
        self.hidden_dim = hidden_dim
        self.dropout = dropout
        self.softmax_dropout = softmax_dropout
        self.transformation_scale_factor = transformation_scale_factor
        self.num_heads = num_heads

        self.attn_weight_mlp = nn.Sequential(
            nn.Linear(self.node_dim * 2 + self.pair_dim, self.hidden_dim),
            nn.GELU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.GELU(),
            nn.Linear(self.hidden_dim, num_heads),
        )

        self.attn_value_mlp = nn.Sequential(
            nn.Linear(self.node_dim + self.pair_dim, self.hidden_dim),
            nn.GELU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.GELU(),
            nn.Linear(self.hidden_dim, self.node_dim),
        )

        self.attn_output_linear = nn.Sequential(
            nn.Linear(self.hidden_dim * self.num_heads, self.node_dim),
            nn.Dropout(self.dropout),
            nn.SyncBatchNorm(self.node_dim),
        )

        self.attn_FFN = nn.Sequential(
            nn.Linear(self.node_dim, self.hidden_dim),
            nn.GELU(),
            nn.Linear(self.hidden_dim, self.node_dim),
            nn.Dropout(self.dropout),
            nn.SyncBatchNorm(self.node_dim),
        )

    def forward(self, s, z, edge_idx):
        src_idx, dst_idx = edge_idx[0], edge_idx[1]

        attn_weight = self.attn_weight_mlp(torch.cat([s[dst_idx], z], dim=1))
        attn_value = self.attn_value_mlp(z)

        if self.training & (self.softmax_dropout > 0):
            attn_weight = softmax_dropout(
                attn_weight, softmax_dropout=self.softmax_dropout, dst_idx=dst_idx
            )

        attn_weight = scatter_softmax(attn_weight, index=dst_idx, dim=0)
        attn_output = attn_weight.unsqueeze(-1) * attn_value.unsqueeze(1)
        attn_output = scatter_sum(attn_output, index=dst_idx, dim=0).flatten(
            start_dim=1
        )

        s = s + self.attn_output_linear(attn_output)
        s = s + self.attn_FFN(s)

        return s

    def sample(self, s, z):
        dst_idx = torch.zeros(z.shape[0], dtype=torch.long, device=z.device)
        attn_weight = self.attn_weight_mlp(torch.cat([s[dst_idx], z], dim=1))
        attn_value = self.attn_value_mlp(z)

        if self.training & (self.softmax_dropout > 0):
            attn_weight = softmax_dropout(
                attn_weight, softmax_dropout=self.softmax_dropout, dst_idx=dst_idx
            )

        attn_weight = scatter_softmax(attn_weight, index=dst_idx, dim=0)
        attn_output = attn_weight.unsqueeze(-1) * attn_value.unsqueeze(1)
        attn_output = scatter_sum(attn_output, index=dst_idx, dim=0).flatten(
            start_dim=1
        )

        s = s + self.attn_output_linear(attn_output)
        s = s + self.attn_FFN(s)

        return s


class InverseFoldingEncoder(nn.Module):
    def __init__(
        self,
        atom_s: int,
        atom_z: int,
        token_s: int,
        token_z: int,
        node_dim: int = 128,
        pair_dim: int = 128,
        hidden_dim: int = 128,
        dropout: float = 0.1,
        softmax_dropout: float = 0.2,
        num_encoder_layers: int = 3,
        transformation_scale_factor: float = 1.0,
        inverse_fold_noise: float = 0.3,
        topk: int = 30,
        num_heads: int = 4,
        enable_input_embedder: bool = False,
        backbone_noise: float = 0.0,
        **kwargs, # old checkpoint compatibility
    ):
        """Initialize the Inverse Folding Encoder."""
        super().__init__()

        self.atom_s = atom_s
        self.atom_z = atom_z
        self.token_s = token_s
        self.token_z = token_z
        self.node_dim = node_dim
        self.pair_dim = pair_dim
        self.hidden_dim = hidden_dim
        self.dropout = dropout
        self.softmax_dropout = softmax_dropout
        self.num_encoder_layers = num_encoder_layers
        self.transformation_scale_factor = transformation_scale_factor
        self.inverse_fold_noise = inverse_fold_noise
        self.topk = topk
        self.backbone_noise = backbone_noise
        self.num_heads = num_heads
        self.r_max = 32
        self.enable_input_embedder = enable_input_embedder
        self.edge_input_dim = (
            256 + 2 * self.r_max + 2 + 1 + 1 + len(const.bond_types) + 1 + 1
        )

        self.linear_token_to_node = nn.Linear(
            135 if not self.enable_input_embedder else self.token_s, self.node_dim
        )
        self.linear_token_to_pair = nn.Linear(self.edge_input_dim, self.pair_dim)

        self.encoder_layers = nn.ModuleList()
        for i in range(self.num_encoder_layers):
            layer = MLPAttnGNN(
                node_dim=node_dim,
                pair_dim=pair_dim,
                hidden_dim=hidden_dim,
                dropout=dropout,
                softmax_dropout=softmax_dropout,
                transformation_scale_factor=transformation_scale_factor,
                num_heads=num_heads,
            )
            self.encoder_layers.append(layer)

        self.distance_gaussian_smearing = GaussianSmearing(
            start=0.0,
            stop=20.0,
            num_gaussians=16,
        )

    @torch.no_grad()
    def init_knn_graph(
        self, feats: Dict[str, Tensor], noisy_coords: Optional[Tensor] = None
    ) -> Tuple[Tensor, Tensor]:
        valid_mask = (
            feats["token_resolved_mask"].bool() & feats["token_pad_mask"].bool()
        )
        B, N = valid_mask.shape
        valid_mask_pair = valid_mask.unsqueeze(1) & valid_mask.unsqueeze(2)
        token_index = (valid_mask.flatten().cumsum(dim=0) - 1).view(B, N)
        topk = min(self.topk, N)

        if noisy_coords is not None and "token_to_rep_atom" in feats:
            coords = torch.bmm(
                feats["token_to_rep_atom"].float(), noisy_coords.view(B, -1, 3).float()
            )
        else:
            coords = feats["center_coords"]
            if (not self.training) and self.backbone_noise > 0:
                coords = coords + torch.randn_like(coords) * self.backbone_noise
        dists = torch.cdist(coords, coords)
        dists = dists.masked_fill(~valid_mask_pair, float("inf"))
        src_idx = torch.topk(dists, topk, largest=False).indices
        dst_idx = torch.arange(N, device=src_idx.device)[None, :, None].expand(
            B, -1, topk
        )

        assert feats["token_bonds"].shape[-1] == 1
        token_bonds = feats["token_bonds"][..., 0]
        type_bonds = feats["type_bonds"]
        token_bonds = torch.gather(token_bonds, 2, src_idx)
        type_bonds = torch.gather(type_bonds, 2, src_idx)

        src_idx, dst_idx = src_idx.flatten(start_dim=1), dst_idx.flatten(start_dim=1)
        token_bonds, type_bonds = token_bonds.flatten(), type_bonds.flatten()

        src_valid_mask = torch.gather(valid_mask, 1, src_idx).flatten()
        dst_valid_mask = torch.gather(valid_mask, 1, dst_idx).flatten()
        edge_valid_mask = src_valid_mask & dst_valid_mask

        src_idx = torch.gather(token_index, 1, src_idx).flatten()[edge_valid_mask]
        dst_idx = torch.gather(token_index, 1, dst_idx).flatten()[edge_valid_mask]
        edge_idx = torch.stack([src_idx, dst_idx], dim=0)

        token_bonds, type_bonds = (
            token_bonds[edge_valid_mask],
            type_bonds[edge_valid_mask],
        )
        type_bonds = one_hot(type_bonds, num_classes=len(const.bond_types) + 1)
        bond = torch.cat([token_bonds[..., None], type_bonds], dim=-1)

        return edge_idx, valid_mask, bond

    @torch.no_grad()
    def extract_geo_feat(
        self,
        feats: Dict[str, Tensor],
        edge_idx: Tensor,
        valid_mask: Tensor,
        noisy_coords: Optional[Tensor] = None,
    ) -> Tensor:
        src_idx, dst_idx = edge_idx[0], edge_idx[1]
        token_to_bb4_atoms = feats["token_to_bb4_atoms"]
        if noisy_coords is not None:
            r = noisy_coords
        else:
            r = feats["coords"]
            noise_std = self.inverse_fold_noise if self.training else self.backbone_noise
            if noise_std > 0:
                r = r + torch.randn_like(r) * noise_std
        B, N = valid_mask.shape
        r_repr = torch.bmm(
            token_to_bb4_atoms.float().view(B, N * 4, -1), r.view(B, -1, 3)
        )
        r_repr = r_repr.reshape(B, N, 4, 3)
        r_repr = r_repr[valid_mask]

        dist = torch.norm(
            r_repr[src_idx, None] - r_repr[dst_idx, :, None], dim=-1
        ).flatten(start_dim=1)
        dist = self.distance_gaussian_smearing(dist)
        return dist

    @torch.no_grad()
    def extract_attr_feat(
        self, feats: Dict[str, Tensor], edge_idx: Tensor, valid_mask: Tensor
    ) -> Tensor:
        src_idx, dst_idx = edge_idx[0], edge_idx[1]

        feature_asym_id = feats["feature_asym_id"][valid_mask]
        b_same_chain = feature_asym_id[src_idx] == feature_asym_id[dst_idx]

        feature_residue_index = feats["feature_residue_index"][valid_mask]
        b_same_residue = (
            feature_residue_index[src_idx] == feature_residue_index[dst_idx]
        )
        d_residue = feature_residue_index[dst_idx] - feature_residue_index[src_idx]
        d_residue = torch.clip(
            d_residue + self.r_max,
            0,
            2 * self.r_max,
        )
        d_residue = torch.where(
            b_same_chain,
            d_residue,
            torch.zeros_like(d_residue) + 2 * self.r_max + 1,
        )
        a_rel_pos = one_hot(d_residue, 2 * self.r_max + 2)

        edge_attr = torch.cat(
            [
                a_rel_pos.float(),
                b_same_chain[..., None].float(),
                b_same_residue[..., None].float(),
            ],
            dim=-1,
        )

        b_standard = feats["is_standard"].bool()[valid_mask][..., None]
        mol_type = feats["mol_type"][valid_mask]
        mol_type_one_hot = F.one_hot(mol_type, num_classes=len(const.chain_type_ids))
        nonpolymer_mask = mol_type == const.chain_type_ids["NONPOLYMER"]
        modified = feats["modified"].unsqueeze(-1)[valid_mask]

        atom_feats = torch.cat(
            [
                feats["ref_charge"].unsqueeze(-1),
                feats["ref_element"],
            ],
            dim=-1,
        )

        with torch.autocast("cuda", enabled=False):
            atom_to_token = feats["atom_to_token"].float()
            atom_to_token_mean = atom_to_token / (
                atom_to_token.sum(dim=1, keepdim=True) + 1e-6
            )
            a = torch.bmm(atom_to_token_mean.transpose(1, 2), atom_feats)

            atom_mask = feats["atom_pad_mask"]
            atom_padding_sum_to_token = torch.bmm(
                atom_to_token.transpose(1, 2), 1 - atom_mask.unsqueeze(-1)
            )
            assert atom_padding_sum_to_token[valid_mask].sum() == 0
        a = a[valid_mask]

        node_attr = torch.cat(
            [
                b_standard.float(),
                modified,
                mol_type_one_hot.float(),
                a,
            ],
            dim=-1,
        )

        return node_attr, edge_attr

    def _backbone_noise_mask(self, feats: Dict[str, Tensor]) -> Optional[Tensor]:
        """Atoms that ``backbone_noise`` is allowed to perturb, shape ``(B, A)``.

        ``backbone_noise`` is documented as noise "added to all backbone atoms
        (N, CA, C, O)", and it exists to stop the sequence model over-reading
        exact backbone geometry. Applying it to the whole all-atom tensor also
        jitters ligand and metal coordinates, which blurs precisely the
        metal-site geometry a coordinating sequence has to be chosen for.

        Returns ``None`` when the features needed to identify protein backbone
        atoms are absent, in which case the caller falls back to noising
        everything, as before.
        """
        mask: Optional[Tensor] = None

        if "backbone_mask" in feats:
            bb = feats["backbone_mask"].bool()
            if bb.dim() == 1:
                bb = bb.unsqueeze(0)
            mask = bb

        # Restrict to protein atoms. This is what keeps noise off the metals
        # even in a featurisation that carries no explicit backbone mask.
        if "atom_to_token" in feats and "mol_type" in feats:
            is_protein_token = (
                feats["mol_type"] == const.chain_type_ids["PROTEIN"]
            ).to(feats["atom_to_token"].dtype)
            atom_is_protein = (
                torch.bmm(
                    feats["atom_to_token"].float(),
                    is_protein_token.float().unsqueeze(-1),
                ).squeeze(-1)
                > 0.5
            )
            mask = atom_is_protein if mask is None else (mask & atom_is_protein)

        return mask

    def forward(self, feats):
        noisy_coords = None
        if (not self.training) and self.backbone_noise > 0 and "coords" in feats:
            coords = feats["coords"]
            noise = torch.randn_like(coords) * self.backbone_noise
            noise_mask = self._backbone_noise_mask(feats)
            if noise_mask is not None:
                original_shape = noise.shape
                flat = noise.view(original_shape[0], -1, 3)
                n_atoms = min(flat.shape[1], noise_mask.shape[-1])
                keep = torch.zeros(
                    flat.shape[:2], dtype=torch.bool, device=flat.device
                )
                keep[:, :n_atoms] = noise_mask[:, :n_atoms]
                noise = (flat * keep.unsqueeze(-1).to(flat.dtype)).view(original_shape)
            noisy_coords = coords + noise
        edge_idx, valid_mask, bond = self.init_knn_graph(
            feats, noisy_coords=noisy_coords
        )
        geo_feat = self.extract_geo_feat(
            feats, edge_idx, valid_mask, noisy_coords=noisy_coords
        )
        node_attr, edge_attr = self.extract_attr_feat(feats, edge_idx, valid_mask)
        if self.enable_input_embedder:
            node_attr = feats["s_inputs"][valid_mask]

        N = valid_mask.sum()
        s = self.linear_token_to_node(node_attr)
        z = self.linear_token_to_pair(torch.cat([geo_feat, edge_attr, bond], dim=-1))

        for layer in self.encoder_layers:
            s, z = layer(s, z, edge_idx)

        return edge_idx, valid_mask, s, z



class InverseFoldingDecoder(nn.Module):
    def __init__(
        self,
        atom_s: int,
        atom_z: int,
        token_s: int,
        token_z: int,
        node_dim: int = 128,
        pair_dim: int = 128,
        hidden_dim: int = 128,
        dropout: float = 0.1,
        softmax_dropout: float = 0.2,
        num_encoder_layers: int = 3,
        transformation_scale_factor: float = 1.0,
        inverse_fold_noise: float = 0.3,
        topk: int = 30,
        num_heads: int = 4,
        num_decoder_layers: int = 3,
        inverse_fold_restriction: List[str] = [],
        sampling_temperature: float = 0.1,
        tie_symmetric_sequences: bool = True,
        heteromer_anti_correlation: bool = False,
        anti_correlation_strength: float = 0.0,
        anti_correlation_mode: str = "exact",
        anti_correlation_surface_only: bool = False,
        double_tape_core_bias: float = 0.0,
        double_tape_aromatic_bias: float = 0.0,
        double_tape_polar_bias: float = 0.0,
        background_unbias_strength: float = 0.0,
        top_p: float = 1.0,
        repetition_penalty: float = 0.0,
        aa_bias: str = "",
        helix_propensity_bias: float = 0.0,
        helix_bias_exempt: str = "",
        **kwargs, # old checkpoint compatibility
    ):
        super().__init__()
        self.atom_s = atom_s
        self.atom_z = atom_z
        self.token_s = token_s
        self.token_z = token_z
        self.node_dim = node_dim
        self.pair_dim = pair_dim
        self.hidden_dim = hidden_dim
        self.dropout = dropout
        self.softmax_dropout = softmax_dropout
        self.num_encoder_layers = num_encoder_layers
        self.transformation_scale_factor = transformation_scale_factor
        self.inverse_fold_noise = inverse_fold_noise
        self.topk = topk
        self.num_heads = num_heads
        self.num_res_type = const.num_tokens
        self.num_decoder_layers = num_decoder_layers
        self.inverse_fold_restriction = inverse_fold_restriction
        # A non-positive temperature is a request for greedy decoding, not a
        # divisor: 0.0 produced inf/nan and crashed torch.multinomial, and a
        # negative value would invert the distribution. Both map to argmax,
        # which is what ``sampling_temperature=None`` already means.
        if sampling_temperature is not None and sampling_temperature <= 0.0:
            warnings.warn(
                f"sampling_temperature={sampling_temperature} is not positive; "
                "decoding greedily (argmax) instead.",
                RuntimeWarning,
                stacklevel=2,
            )
            sampling_temperature = None
        self.sampling_temperature = sampling_temperature
        self.tie_symmetric_sequences = tie_symmetric_sequences
        self.heteromer_anti_correlation = heteromer_anti_correlation or (anti_correlation_strength > 0.0)
        self.anti_correlation_strength = (
            20.0
            if (heteromer_anti_correlation and anti_correlation_strength == 0.0)
            else anti_correlation_strength
        )
        self.anti_correlation_mode = anti_correlation_mode
        self.register_buffer(
            "anti_correlation_weights",
            get_anti_correlation_weights(anti_correlation_mode),
            persistent=False,
        )
        self.anti_correlation_surface_only = anti_correlation_surface_only
        self.double_tape_core_bias = double_tape_core_bias
        self.double_tape_aromatic_bias = double_tape_aromatic_bias
        self.double_tape_polar_bias = double_tape_polar_bias
        self.background_unbias_strength = background_unbias_strength
        self.top_p = top_p
        self.repetition_penalty = repetition_penalty
        self.aa_bias = aa_bias
        self.helix_propensity_bias = helix_propensity_bias
        self.helix_bias_exempt = helix_bias_exempt
        # Residues listed in helix_bias_exempt keep a zero helix-propensity
        # penalty. His and Cys are mediocre helix formers (0.61 and 0.68
        # kcal/mol), so an unqualified helix bias would suppress exactly the
        # residues a metal-binding design needs at its coordination sites.
        helix_cost = HELIX_PROPENSITY_COST.clone()
        for letter in str(helix_bias_exempt or "").strip().upper():
            token = const.prot_letter_to_token.get(letter)
            if token in const.canonical_tokens:
                helix_cost[const.canonical_tokens.index(token)] = 0.0
            elif letter:
                warnings.warn(
                    f"Ignoring unrecognized amino acid {letter!r} in helix_bias_exempt.",
                    RuntimeWarning,
                    stacklevel=2,
                )
        self.register_buffer(
            "helix_propensity_cost", helix_cost, persistent=False
        )

        self.decoder_layers = nn.ModuleList()
        self.inf = 10**6
        for i in range(self.num_decoder_layers):
            layer = MLPAttnGNNDecoder(
                node_dim=node_dim,
                pair_dim=pair_dim,
                hidden_dim=hidden_dim,
                dropout=dropout,
                softmax_dropout=softmax_dropout,
                transformation_scale_factor=transformation_scale_factor,
                num_heads=num_heads,
            )
            self.decoder_layers.append(layer)

        self.seq_to_s = nn.Linear(const.num_tokens, self.node_dim)
        self.predictor = nn.Linear(self.node_dim, const.num_tokens, bias=False)

        with torch.no_grad():
            # init the output of the predictor to be zero
            self.predictor.weight.zero_()

    def _build_symmetric_groups(
        self,
        feats: Dict[str, Tensor],
        valid_mask: Tensor,
        design_mask: Tensor,
    ) -> Tuple[Dict[int, List[int]], Dict[int, int]]:
        """Build mapping from positions to symmetric groups for homomer tying."""
        from collections import defaultdict

        symmetric_group = feats["symmetric_group"][valid_mask]
        res_idx = feats["feature_residue_index"][valid_mask]

        # Group by (symmetric_group, res_idx) - positions that should share sequence
        key_to_positions = defaultdict(list)

        num_nodes = symmetric_group.shape[0]
        for i in range(num_nodes):
            if design_mask[i]:
                group = symmetric_group[i].item()
                if group > 0:  # 0 = no group
                    key = (group, res_idx[i].item())
                    key_to_positions[key].append(i)

        # Build symmetric groups (only groups with >1 member)
        sym_groups = {}
        position_to_group = {}
        group_id = 0

        for positions in key_to_positions.values():
            if len(positions) > 1:
                sym_groups[group_id] = positions
                for pos in positions:
                    position_to_group[pos] = group_id
                group_id += 1

        return sym_groups, position_to_group

    def forward(self, s, z, edge_idx, valid_mask, feats):
        with torch.no_grad():
            src_idx, dst_idx = edge_idx[0], edge_idx[1]
            rand = torch.rand(valid_mask.sum(), device=valid_mask.device)
            res_type_edge_visibility = rand[src_idx] < rand[dst_idx]
            res_type_clone = feats["res_type_clone"].bool()
            res_type_clone = res_type_clone[valid_mask][src_idx]
            res_type_clone = res_type_clone * res_type_edge_visibility[:, None]
            res_type_clone = res_type_clone.to(z)
        res_rep = self.seq_to_s(res_type_clone)
        neighbors_rep = torch.concat([z, s[src_idx] + res_rep], dim=-1)
        for layer in self.decoder_layers:
            s = layer(s, neighbors_rep, edge_idx)

        logits = self.predictor(s)

        B, N = valid_mask.shape
        logist_dense = torch.zeros(B, N, self.num_res_type, device=logits.device)
        logist_dense[valid_mask] = logits

        out_dict = {
            "logits": logist_dense,
            "res_type": logist_dense,
            "valid_mask": valid_mask,
        }
        return out_dict

    @torch.no_grad()
    def sample(self, s, z, edge_idx, valid_mask, feats):
        """Sample the output from the decoder."""
        num_nodes = s.shape[0]

        if "inverse_fold_design_mask" in feats:
            design_mask = feats["inverse_fold_design_mask"].bool()[valid_mask]
        else:
            design_mask = feats["design_mask"].bool()[valid_mask]
        num_not_design = (~design_mask).sum().item()
        num_design = design_mask.sum().item()
        assert num_design == num_nodes - num_not_design, (
            f"num_design: {num_design}, num_not_design: {num_not_design}"
        )

        constraint_mask = None
        if "aa_constraint_mask" in feats:
            constraint_mask = feats["aa_constraint_mask"][valid_mask]
        per_residue_mask = build_constraint_logit_mask(
            num_nodes=num_nodes,
            aa_constraint_mask=constraint_mask,
            inverse_fold_restriction=self.inverse_fold_restriction,
            canonical_tokens=const.canonical_tokens,
            inf=self.inf,
            device=s.device,
        )

        if self.aa_bias:
            for raw_term in self.aa_bias.split(","):
                term = raw_term.strip()
                if not term:
                    continue
                if ":" not in term:
                    raise ValueError(
                        f"Invalid aa_bias entry {term!r}; expected '<AA>:<float>'."
                    )
                aa_raw, val_raw = term.split(":", 1)
                aa = aa_raw.strip().upper()
                val = float(val_raw.strip())
                # Support both 1-letter (e.g. 'T') and 3-letter (e.g. 'THR') codes
                token_name = const.prot_letter_to_token.get(aa, aa)
                if token_name in const.canonical_tokens:
                    idx = const.canonical_tokens.index(token_name)
                    per_residue_mask[:, idx] += val
                else:
                    warnings.warn(
                        f"Ignoring unrecognized amino acid {aa!r} in aa_bias.",
                        RuntimeWarning,
                        stacklevel=2,
                    )
        
        if self.background_unbias_strength > 0:
            # Remove the natural-proteome prior: penalize common residues, boost rare ones
            log_prior = torch.log(BG_FREQ.to(device=s.device))
            prior_offset = (log_prior - log_prior.mean()) * self.background_unbias_strength
            per_residue_mask -= prior_offset.unsqueeze(0)

        if self.helix_propensity_bias > 0 and "ss_type" in feats:
            # Push helix-conditioned positions toward residues that actually
            # form helices. The structure trunk already consumes ss_type, but
            # nothing told the sequence model that these positions are meant to
            # be helical, so short designed peptides came back rich in Gly,
            # Pro, beta-branched and aromatic residues and refolded as coil.
            ss = feats["ss_type"][valid_mask]
            is_helix = ss == const.ss_type_ids["HELIX"]
            if is_helix.any():
                cost = self.helix_propensity_cost.to(
                    device=per_residue_mask.device, dtype=per_residue_mask.dtype
                )
                # Subtract a penalty proportional to the experimental helix
                # propensity cost, in plain logit units.
                per_residue_mask[is_helix] -= self.helix_propensity_bias * cost.unsqueeze(0)

        is_inward = None
        is_outward = None
        if (
            self.double_tape_core_bias > 0
            or self.double_tape_aromatic_bias > 0
            or self.double_tape_polar_bias > 0
            or self.anti_correlation_surface_only
        ):
            token_bb4 = feats["token_to_bb4_atoms"].float()
            coords = feats["coords"]
            
            # token_bb4 might be [B, N*4, A] or [B, N, 4, A]
            # coords might be [B, A, 3] or [B, 1, A, 3]
            # Let's flatten to [B, N*4, A] and [B, A, 3]
            B = coords.shape[0]
            A = coords.shape[-2]
            token_bb4_flat = token_bb4.view(B, -1, A)
            coords_flat = coords.view(B, A, 3)
            
            bb4_flat = torch.bmm(token_bb4_flat, coords_flat)
            bb4 = bb4_flat.view(B, -1, 4, 3)[valid_mask]
            
            # Identify inward vs outward positions for double-tape beta strands:
            # By construction and alignment in align_consensus_to_double_tape:
            # - Even 1-indexed residues (0-indexed res_idx % 2 == 1: 2, 4, 6, 8) point inward toward bilayer core.
            # - Odd 1-indexed residues (0-indexed res_idx % 2 == 0: 1, 3, 5, 7, 9) point outward toward solvent.
            res_idx = feats.get("feature_residue_index")
            if res_idx is not None:
                res_idx_valid = res_idx[valid_mask]
                is_inward = (res_idx_valid % 2 == 1)
            else:
                CA = bb4[:, 1]
                asym_id = feats["feature_asym_id"][valid_mask]
                com0 = CA[asym_id % 2 == 0].mean(dim=0)
                com1 = CA[asym_id % 2 == 1].mean(dim=0)
                normal = torch.nn.functional.normalize(com1 - com0, dim=0)
                b = CA - bb4[:, 0]
                c = bb4[:, 2] - CA
                # Standard L-amino-acid virtual C-beta direction:
                # CB - CA = -0.58273431 * (b x c) + 0.56802827 * b - 0.54067466 * c
                vec = (
                    -0.58273431 * torch.linalg.cross(b, c, dim=1)
                    + 0.56802827 * b
                    - 0.54067466 * c
                )
                vec = torch.nn.functional.normalize(vec, dim=1)
                curr_normal = torch.where((asym_id % 2 == 0).unsqueeze(1), normal.unsqueeze(0), -normal.unsqueeze(0))
                dot = (vec * curr_normal).sum(dim=1).clamp(-1, 1)
                is_inward = dot > 0.0

            is_outward = ~is_inward
            
            if self.double_tape_core_bias > 0:
                for token in ("ALA", "VAL", "ILE", "LEU", "MET", "PHE", "TRP"):
                    idx_co = const.canonical_tokens.index(token)
                    per_residue_mask[is_inward, idx_co] += self.double_tape_core_bias
                for token in (
                    "SER", "THR", "ARG", "LYS", "ASP", "GLU", "ASN", "GLN", "HIS"
                ):
                    idx_st = const.canonical_tokens.index(token)
                    per_residue_mask[is_inward, idx_st] -= self.double_tape_core_bias
            
            if self.double_tape_aromatic_bias > 0:
                for token in ("TYR", "TRP"):
                    idx_ar = const.canonical_tokens.index(token)
                    per_residue_mask[is_outward, idx_ar] += self.double_tape_aromatic_bias

            if self.double_tape_polar_bias > 0:
                # Residues able to form salt bridges / H-bonds on the exterior
                for token in (
                    "ARG", "LYS", "ASP", "GLU", "ASN", "GLN", "HIS", "THR", "SER"
                ):
                    idx_po = const.canonical_tokens.index(token)
                    per_residue_mask[is_outward, idx_po] += self.double_tape_polar_bias

        order = torch.randperm(num_nodes, device=s.device).cpu().numpy().tolist()
        # Non-design residues are not sampled and used as the condition. So the order should filter them out.
        if num_not_design > 0:
            id_not_design = torch.where(~design_mask)[0].cpu().numpy().tolist()
            for i in id_not_design:
                order.remove(i)
            decoded_seq = torch.zeros(num_nodes, const.num_tokens, device=s.device)
            logits = torch.zeros(num_nodes, const.num_tokens, device=s.device)
            decoded_seq[~design_mask] = logits[~design_mask] = feats["res_type_clone"][
                valid_mask
            ][~design_mask].float()
        else:
            decoded_seq = torch.zeros(num_nodes, const.num_tokens, device=s.device)
            logits = torch.zeros(num_nodes, const.num_tokens, device=s.device)

        # Build symmetric groups for homomer tying
        if self.tie_symmetric_sequences and "symmetric_group" in feats:
            sym_groups, position_to_group = self._build_symmetric_groups(
                feats, valid_mask, design_mask
            )
            sampled = set(torch.where(~design_mask)[0].cpu().numpy().tolist()) if num_not_design > 0 else set()
        else:
            sym_groups, position_to_group = {}, {}
            sampled = set(torch.where(~design_mask)[0].cpu().numpy().tolist()) if num_not_design > 0 else set()

        partner_positions_map = {}
        if self.heteromer_anti_correlation and self.anti_correlation_strength > 0:
            from collections import defaultdict
            symmetric_group_tensor = feats.get("symmetric_group")
            if symmetric_group_tensor is not None:
                symmetric_group_tensor = symmetric_group_tensor[valid_mask]
            res_idx_tensor = feats.get("feature_residue_index")
            if res_idx_tensor is not None:
                res_idx_tensor = res_idx_tensor[valid_mask]
            else:
                res_idx_tensor = torch.arange(num_nodes, device=s.device)
            asym_id_tensor = feats.get("feature_asym_id")
            if asym_id_tensor is not None:
                asym_id_tensor = asym_id_tensor[valid_mask]

            use_sym_group = False
            if symmetric_group_tensor is not None:
                sym_design = symmetric_group_tensor[design_mask]
                unique_sym = torch.unique(sym_design[sym_design > 0]).tolist()
                if len(unique_sym) >= 2:
                    use_sym_group = True

            if use_sym_group:
                entity_tensor = symmetric_group_tensor
            elif asym_id_tensor is not None:
                entity_tensor = asym_id_tensor
            else:
                entity_tensor = None

            if entity_tensor is not None:
                pos_by_entity_res = defaultdict(list)
                for pos in range(num_nodes):
                    if design_mask[pos]:
                        ent = entity_tensor[pos].item()
                        if use_sym_group and ent == 0:
                            continue
                        r_idx = res_idx_tensor[pos].item()
                        pos_by_entity_res[(ent, r_idx)].append(pos)

                # Determine relative strand orientation across entities by comparing
                # closest chain pairs between entity A and entity B (per-chain directions
                # avoid cancellation when antiparallel layers point in opposite directions).
                is_anti_global = None
                if "is_antiparallel" in feats:
                    anti_feat = feats["is_antiparallel"]
                    if isinstance(anti_feat, torch.Tensor):
                        is_anti_global = bool(anti_feat.flatten()[0].item())
                    elif isinstance(anti_feat, bool):
                        is_anti_global = anti_feat

                chain_strand_dir: dict[int, tuple[int, Tensor, Tensor]] = {}
                token_bb4 = feats.get("token_to_bb4_atoms")
                coords = feats.get("coords")
                if token_bb4 is not None and coords is not None:
                    try:
                        B = coords.shape[0]
                        A = coords.shape[-2]
                        token_bb4_flat = token_bb4.float().view(B, -1, A)
                        coords_flat = coords.float().view(B, A, 3)
                        bb4_flat = torch.bmm(token_bb4_flat, coords_flat)
                        ca_all = bb4_flat.view(B, -1, 4, 3)[valid_mask][:, 1]

                        positions_by_chain: dict[int, list[int]] = defaultdict(list)
                        chain_to_entity: dict[int, int] = {}
                        for pos in range(num_nodes):
                            if not design_mask[pos]:
                                continue
                            ent = entity_tensor[pos].item()
                            if use_sym_group and ent == 0:
                                continue
                            c_id = (
                                int(asym_id_tensor[pos].item())
                                if asym_id_tensor is not None
                                else int(ent)
                            )
                            positions_by_chain[c_id].append(pos)
                            chain_to_entity[c_id] = int(ent)

                        for c_id, c_positions in positions_by_chain.items():
                            if len(c_positions) >= 2:
                                c_positions.sort(
                                    key=lambda p: res_idx_tensor[p].item()
                                )
                                k = max(1, len(c_positions) // 4)
                                v = ca_all[c_positions[-k:]].mean(
                                    dim=0
                                ) - ca_all[c_positions[:k]].mean(dim=0)
                                norm = v.norm()
                                if norm > 1e-4:
                                    com = ca_all[c_positions].mean(dim=0)
                                    chain_strand_dir[c_id] = (
                                        chain_to_entity[c_id],
                                        v / norm,
                                        com,
                                    )
                    except Exception:
                        pass

                def are_entities_antiparallel(e_a: int, e_b: int) -> bool:
                    chains_a = [
                        (v, com)
                        for ent_c, v, com in chain_strand_dir.values()
                        if ent_c == e_a
                    ]
                    chains_b = [
                        (v, com)
                        for ent_c, v, com in chain_strand_dir.values()
                        if ent_c == e_b
                    ]
                    if chains_a and chains_b:
                        # Compare each chain in A to its spatially nearest chain in B
                        dots = []
                        for v_a, com_a in chains_a:
                            best_v_b = min(
                                chains_b,
                                key=lambda item: float(
                                    torch.linalg.norm(com_a - item[1]).item()
                                ),
                            )[0]
                            dots.append(float(torch.dot(v_a, best_v_b).item()))
                        mean_dot = sum(dots) / len(dots)
                        if abs(mean_dot) > 1e-3:
                            return mean_dot < 0.0
                    if is_anti_global is not None:
                        return is_anti_global
                    return False

                entities = list(set(ent for (ent, _) in pos_by_entity_res))
                min_res = {
                    ent: min(r for (e, r) in pos_by_entity_res if e == ent)
                    for ent in entities
                }
                max_res = {
                    ent: max(r for (e, r) in pos_by_entity_res if e == ent)
                    for ent in entities
                }
                mid_res = {
                    ent: (min_res[ent] + max_res[ent]) / 2.0
                    for ent in entities
                }

                for (ent, r_idx), pos_list in pos_by_entity_res.items():
                    for pos in pos_list:
                        if self.anti_correlation_surface_only and is_outward is not None:
                            if not is_outward[pos].item():
                                partner_positions_map[pos] = []
                                continue

                        other_positions = []
                        seen_partner_positions = set()
                        for other_ent in entities:
                            if other_ent == ent:
                                continue
                            target_partner_res = []
                            if are_entities_antiparallel(ent, other_ent):
                                antiparallel_r = int(
                                    round(
                                        mid_res[other_ent]
                                        - (r_idx - mid_res[ent])
                                    )
                                )
                                target_partner_res.append(antiparallel_r)
                                # Also penalize the parallel same-index position so a
                                # non-palindromic strand cannot copy its partner verbatim.
                                parallel_r = int(
                                    round(
                                        mid_res[other_ent]
                                        + (r_idx - mid_res[ent])
                                    )
                                )
                                if parallel_r != antiparallel_r:
                                    target_partner_res.append(parallel_r)
                            else:
                                target_partner_res.append(
                                    int(
                                        round(
                                            mid_res[other_ent]
                                            + (r_idx - mid_res[ent])
                                        )
                                    )
                                )

                            for partner_r in target_partner_res:
                                partner_candidates = pos_by_entity_res.get(
                                    (other_ent, partner_r), []
                                )
                                if (
                                    self.anti_correlation_surface_only
                                    and is_outward is not None
                                ):
                                    partner_candidates = [
                                        p
                                        for p in partner_candidates
                                        if is_outward[p].item()
                                    ]
                                for p in partner_candidates:
                                    if p not in seen_partner_positions:
                                        seen_partner_positions.add(p)
                                        other_positions.append(p)

                        partner_positions_map[pos] = other_positions

        # Track sampled residues for windowed repetition penalty (penalizing consecutive identical residues)
        sampled_by_chain_res = {}
        node_chain = []
        node_res_idx = []
        if self.repetition_penalty > 0:
            node_chain = feats["feature_asym_id"][valid_mask].cpu().numpy().tolist()
            if "feature_residue_index" in feats:
                node_res_idx = feats["feature_residue_index"][valid_mask].cpu().numpy().tolist()
            else:
                node_res_idx = list(range(len(node_chain)))

        src_idx, dst_idx = edge_idx[0], edge_idx[1]

        # decoding in order
        for i in order:
            # Skip if already sampled (symmetric position was processed earlier)
            if self.tie_symmetric_sequences and i in sampled:
                continue

            # Get symmetric positions (or just [i] if no symmetry)
            if self.tie_symmetric_sequences and i in position_to_group:
                positions = sym_groups[position_to_group[i]]
            else:
                positions = [i]

            # Aggregate logits from all symmetric positions
            aggregated_logits = None
            for pos in positions:
                s_pos = s[pos : pos + 1]
                edge_mask_pos = dst_idx == pos
                z_pos = z[edge_mask_pos]
                src_idx_pos = src_idx[edge_mask_pos]
                res_type_pos = decoded_seq[src_idx_pos]
                res_rep = self.seq_to_s(res_type_pos)
                neighbors_rep_pos = torch.concat([z_pos, s[src_idx_pos] + res_rep], dim=-1)

                s_temp = s_pos
                for layer in self.decoder_layers:
                    s_temp = layer.sample(s_temp, neighbors_rep_pos)

                logits_pos = self.predictor(s_temp)
                if aggregated_logits is None:
                    aggregated_logits = logits_pos
                else:
                    aggregated_logits = aggregated_logits + logits_pos

            # Average logits across symmetric positions
            aggregated_logits = aggregated_logits / len(positions)

            # Combine per-residue masks across all symmetric positions:
            # hard blocks (-inf) propagate as union, soft logit biases are averaged.
            group_masks = per_residue_mask[positions]
            hard_block_union = (group_masks <= -self.inf * 0.5).any(dim=0, keepdim=True)
            combined_mask = group_masks.mean(dim=0, keepdim=True)
            combined_mask = torch.where(
                hard_block_union,
                torch.full_like(combined_mask, -self.inf),
                combined_mask,
            )

            # Sample from aggregated logits.
            # Model logits and design biases are kept separate so temperature
            # can be applied to the model distribution only -- see below.
            model_logits = aggregated_logits[
                :,
                const.canonicals_offset : len(const.canonical_tokens)
                + const.canonicals_offset,
            ]
            design_bias = combined_mask

            # Windowed repetition penalty: penalize consecutive identical residues (|r - r'| == 1)
            # while allowing alternating amphipathic patterns (i, i+2)
            if self.repetition_penalty > 0:
                rep_pen = torch.zeros(len(const.canonical_tokens), device=s.device)
                for pos in positions:
                    c = node_chain[pos]
                    r = node_res_idx[pos]
                    for neighbor_r in (r - 1, r + 1):
                        if (c, neighbor_r) in sampled_by_chain_res:
                            rep_pen[sampled_by_chain_res[(c, neighbor_r)]] += self.repetition_penalty
                if len(positions) > 0:
                    rep_pen = rep_pen / len(positions)
                design_bias = design_bias - rep_pen[None]

            # ``pred_canonical`` is the un-tempered sum, used for greedy decoding
            # and kept for the returned logits.
            pred_canonical = model_logits + design_bias

            if self.sampling_temperature is None:
                ids_canonical = torch.argmax(pred_canonical, dim=-1)
            else:
                # Apply temperature to the model logits only, then add the
                # design biases in plain logit units:
                #     softmax(logits / T + bias)
                # rather than softmax((logits + bias) / T).
                # Under the latter, every bias (aa_bias, repetition_penalty,
                # background_unbias_strength, the double_tape_* terms, per-residue
                # weight constraints and anti_correlation_strength) was silently
                # divided by T, so at the typical inverse_temp of 0.15 a nominal
                # bias of 1.0 acted as 6.67 logits and its strength changed
                # whenever the temperature changed. Hard blocks are -inf and are
                # unaffected by either arrangement.
                probs = F.softmax(
                    model_logits / self.sampling_temperature + design_bias, dim=-1
                )
                if self.top_p < 1.0:
                    sorted_probs, sorted_idx = torch.sort(probs, descending=True, dim=-1)
                    cum_probs = torch.cumsum(sorted_probs, dim=-1)
                    # Always keep the most probable residue
                    remove_sorted = (cum_probs - sorted_probs) > self.top_p
                    remove = torch.zeros_like(remove_sorted).scatter(
                        1, sorted_idx, remove_sorted
                    )
                    probs = probs.masked_fill(remove, 0.0)
                    probs = probs / probs.sum(dim=-1, keepdim=True)
                ids_canonical = torch.multinomial(probs, num_samples=1).squeeze(-1)

            ids = ids_canonical + const.canonicals_offset
            pred_one_hot = F.one_hot(ids, num_classes=const.num_tokens)

            # Apply same residue to all symmetric positions
            for pos in positions:
                decoded_seq[pos] = pred_one_hot
                logits[pos] = aggregated_logits
                sampled.add(pos)
                if self.repetition_penalty > 0:
                    sampled_by_chain_res[(node_chain[pos], node_res_idx[pos])] = ids_canonical.item()

            if self.heteromer_anti_correlation and self.anti_correlation_strength > 0:
                partner_positions = partner_positions_map.get(i)
                if partner_positions:
                    unvisited_partners = [p for p in partner_positions if p not in sampled]
                    if unvisited_partners:
                        penalty = (
                            self.anti_correlation_strength
                            * self.anti_correlation_weights[ids_canonical.item()].to(
                                device=per_residue_mask.device
                            )
                        )
                        per_residue_mask[unvisited_partners] -= penalty

        n_tokens = valid_mask.shape[1]
        res_type = torch.zeros(1, n_tokens, self.num_res_type, device=s.device)
        res_type[valid_mask] = decoded_seq
        unk_ids = torch.full(
            [(~valid_mask).sum().item()], const.tokens.index("UNK"), device=s.device
        )
        unk_value = F.one_hot(unk_ids, num_classes=const.num_tokens)
        res_type[~valid_mask] = unk_value.float()
        feats["res_type"] = res_type.long()

        logist_dense = torch.zeros(1, n_tokens, self.num_res_type, device=logits.device)
        logist_dense[valid_mask] = logits
        logist_dense[~valid_mask] = feats["res_type_clone"][~valid_mask].float()

        out_dict = {
            "logits": logist_dense,
            "res_type": res_type,
            "valid_mask": valid_mask,
        }
        out_dict["sample_atom_coords"] = feats["coords"][0]
        return out_dict
