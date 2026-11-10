"""Normalize the documented list/BatchEncoding chat-template return forms."""
from collections.abc import Mapping


def chat_template_ids(tokenizer, messages, **kwargs):
    encoded = tokenizer.apply_chat_template(messages, tokenize=True, return_dict=False, **kwargs)
    ids = encoded['input_ids'] if isinstance(encoded, Mapping) else encoded
    return list(ids)
