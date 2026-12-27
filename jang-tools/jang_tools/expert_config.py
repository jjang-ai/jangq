"""Keep the expert count in config.json right after pruning."""

EXPERT_COUNT_KEYS = ("num_experts", "n_routed_experts", "num_local_experts",
                     "num_routed_experts", "moe_num_experts")


def set_pruned_expert_count(cfg: dict, count: int, *, key: str = "num_experts") -> None:
    """Set the routed count where the text settings are, and in every other copy of it."""
    # A new text_config with only the count would hide the sizes of a flat model.
    text = cfg.get("text_config") or cfg
    text[key] = count
    for section in (cfg, text):
        for alias in EXPERT_COUNT_KEYS:
            if isinstance(section.get(alias), int):
                section[alias] = count
