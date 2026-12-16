"""CTC Greedy Decoder for Vietnamese Sign Language (VSL400).

Decodes model logits into Vietnamese Gloss sequences:
1. Argmax over vocabulary dimension
2. Collapse consecutive repeating tokens
3. Remove CTC Blank tokens (ID 400)
4. Map token IDs to Vietnamese Gloss labels
"""

import json
from pathlib import Path
from typing import Dict, List, Tuple, Union, Any
import torch


class CTCDecoder:
    def __init__(
        self,
        label_map_path: Union[str, Path],
        blank_id: int = 400,
    ):
        self.blank_id = blank_id
        self.label_map_path = Path(label_map_path)
        self.label_to_id: Dict[str, int] = {}
        self.id_to_label: Dict[int, str] = {}
        self._load_label_map()

    def _load_label_map(self):
        if not self.label_map_path.exists():
            raise FileNotFoundError(f"Label map not found at {self.label_map_path}")

        with open(self.label_map_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        # Handle various formats: {"label_to_id": ..., "id_to_label": ...} or direct dict
        if "label_to_id" in data:
            self.label_to_id = data["label_to_id"]
        if "id_to_label" in data:
            self.id_to_label = {int(k): v for k, v in data["id_to_label"].items()}
        else:
            self.id_to_label = {v: k for k, v in self.label_to_id.items()}

        if len(self.id_to_label) != 400:
            raise ValueError(f"Expected exactly 400 labels, found {len(self.id_to_label)}")

    def decode_greedy(
        self,
        logits: torch.Tensor,
    ) -> Tuple[List[str], List[int], List[int], float]:
        """Performs greedy CTC decoding on logits.
        Args:
            logits: Tensor of shape (T, C) or (1, T, C)
        Returns:
            gloss_sequence: List of predicted Vietnamese Gloss strings
            collapsed_tokens: List of token IDs after collapsing and removing blank
            raw_tokens: Raw argmax token IDs for all time steps
            blank_ratio: Ratio of time steps where the blank token was predicted
        """
        if logits.dim() == 3:
            logits = logits.squeeze(0)  # (T, C)

        if logits.size(0) == 0:
            return [], [], [], 1.0

        # Step 1: Argmax along class dimension
        raw_tokens = torch.argmax(logits, dim=-1).tolist()

        # Calculate blank ratio
        blank_count = sum(1 for tok in raw_tokens if tok == self.blank_id)
        blank_ratio = blank_count / len(raw_tokens) if len(raw_tokens) > 0 else 1.0

        # Step 2: Collapse consecutive repeats
        collapsed_raw: List[int] = []
        prev_tok = None
        for tok in raw_tokens:
            if tok != prev_tok:
                collapsed_raw.append(tok)
                prev_tok = tok

        # Step 3: Remove CTC Blank token
        collapsed_tokens = [tok for tok in collapsed_raw if tok != self.blank_id]

        # Step 4: Map token IDs to Vietnamese Gloss labels
        gloss_sequence = [
            self.id_to_label[tok]
            for tok in collapsed_tokens
            if tok in self.id_to_label
        ]

        return gloss_sequence, collapsed_tokens, raw_tokens, blank_ratio

    def decode_single_gloss_topk(
        self,
        logits: torch.Tensor,
        k: int = 5,
        conditional_fallback: bool = False,
        temperature: float = 1.0,
        fallback_max_mass: float = 0.90,
    ) -> List[Dict[str, Any]]:
        """Computes single-token CTC diagnostic scores for all 400 hypotheses.
        Returns Top-K candidate glosses with rank, label_id, score, and relative diagnostic confidence.
        Note: Confidence is diagnostic/relative conditional confidence, not calibrated absolute probability.

        Args:
            logits: Tensor of shape (T, C) or (1, T, C).
            k: Number of top non-blank candidates to return.
            conditional_fallback: When False (default, used when greedy CTC matched a gloss),
                computes the 401-hypothesis Bayesian posterior including the all-blank path.
                When True (used in Mode A when greedy CTC emitted all blanks), computes the
                temperature-scaled 400-class conditional posterior P(c | X, |y|=1) attenuated
                by `fallback_max_mass` (<= 0.90) to reflect residual blank uncertainty without
                collapsing borderline predictions to 0.x%.
            temperature: Softmax temperature (> 0) for conditional fallback smoothing.
            fallback_max_mass: Upper probability mass bound (0 < mass <= 1) reserved for
                non-blank classes under conditional fallback.
        """
        if logits.dim() == 2:
            logits = logits.unsqueeze(0)  # (1, T, C)

        B, T, C = logits.shape
        if T == 0:
            return []

        num_classes = min(C - 1, 400)
        # Log softmax: (T, 1, C) for PyTorch CTCLoss
        log_probs = torch.nn.functional.log_softmax(logits, dim=-1).transpose(0, 1)

        # Batch replicate across all candidate classes
        log_probs_exp = log_probs.repeat(1, num_classes, 1)
        targets = torch.arange(num_classes, dtype=torch.long, device=logits.device)
        input_lengths = torch.full((num_classes,), T, dtype=torch.long, device=logits.device)
        target_lengths = torch.ones(num_classes, dtype=torch.long, device=logits.device)

        # Negative CTC loss gives log P(class | sequence)
        ctc_loss = torch.nn.functional.ctc_loss(
            log_probs_exp,
            targets,
            input_lengths,
            target_lengths,
            blank=self.blank_id,
            reduction="none",
            zero_infinity=True,
        )
        log_p = -ctc_loss

        if conditional_fallback:
            # Conditional single-gloss posterior across the 400 VSL classes:
            # P(c | X, |y|=1) with temperature scaling & blank-uncertainty attenuation (<= 90%).
            safe_temp = max(float(temperature), 1e-3)
            safe_mass = min(max(float(fallback_max_mass), 0.0), 1.0)
            class_probs = torch.nn.functional.softmax(log_p / safe_temp, dim=0) * safe_mass
        else:
            # Exact log-probability of the all-blank (no-sign) alignment path: sum_t log P(blank | t)
            log_p_blank = log_probs[:, 0, self.blank_id].sum().unsqueeze(0)

            # Numerically stable Bayesian posterior across all 400 single-gloss hypotheses + all-blank hypothesis.
            # Properly accounts for CTC Blank and all competing classes so blank-dominated inputs never inflate to 80-99%,
            # while avoiding exp() underflow on long/noisy sequences.
            all_probs = torch.nn.functional.softmax(torch.cat([log_p, log_p_blank], dim=0), dim=0)
            class_probs = all_probs[:num_classes]

        # Extract Top-K non-blank candidates
        actual_k = min(k, num_classes)
        topk_scores, topk_indices = torch.topk(log_p, actual_k)
        topk_probs = class_probs[topk_indices].tolist()
        scores_list = topk_scores.tolist()
        indices_list = topk_indices.tolist()

        candidates = []
        for rank, (idx, score, prob) in enumerate(zip(indices_list, scores_list, topk_probs), start=1):
            candidates.append({
                "rank": rank,
                "label_id": int(idx),
                "gloss": self.id_to_label.get(int(idx), f"GLOSS_{idx}"),
                "log_score": round(float(score), 4),
                "diagnostic_confidence": round(float(prob), 4),
            })
        return candidates

