"""Normalize Qwen3.5 nested text config for this SGLang process tree."""

try:
    import sglang.srt.utils.hf_transformers_utils as hf_utils
    import sglang.srt.configs.model_config as model_config

    _original_get_hf_text_config = hf_utils.get_hf_text_config

    def _get_hf_text_config_compat(config):
        nested = getattr(config, "text_config", None)
        sub_configs = getattr(config, "sub_configs", {})
        nested_class = sub_configs.get("text_config") if isinstance(sub_configs, dict) else None
        if (
            getattr(config, "model_type", None) == "qwen3_5_moe"
            and isinstance(nested, dict)
            and nested_class is not None
        ):
            config.text_config = nested_class(**nested)
        return _original_get_hf_text_config(config)

    hf_utils.get_hf_text_config = _get_hf_text_config_compat
    model_config.get_hf_text_config = _get_hf_text_config_compat
except Exception:
    # Keep startup errors visible to SGLang rather than masking the import failure.
    raise
