"""Architecture-preserving Knowledge Distillation from k2-fsa/OmniVoice."""

from distill.omnivoice_kd.train_kd import compute_weighted_kd_loss, select_layer_indices

__all__ = ["compute_weighted_kd_loss", "select_layer_indices"]
