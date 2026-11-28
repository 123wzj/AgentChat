"""Bounded source fragments; ordinary interactions remain atomic when they fit."""
from agentchat.services.memory.context import tokens


def bounded_batches(groups, cap):
    """Split exceptional oversized interactions into explicitly labelled ranges.

    References keep the original ID, with character offsets for reproducibility.
    A fragment may only provide evidence from its own content; callers validate
    quotations against both the fragment and the authoritative source.
    """
    pieces = []
    for group in groups:
        if tokens(group) <= cap:
            pieces.append(group)
            continue
        for record in group:
            if tokens([record]) <= cap:
                pieces.append([record])
                continue
            content = record["content"]
            if not isinstance(content, str):
                raise ValueError("多模态原文需先转换为可引用的文字或附件范围")
            offset = 0
            while offset < len(content):
                low, high, best = 1, len(content) - offset, 0
                while low <= high:
                    size = (low + high) // 2
                    fragment = {**record, "content": content[offset:offset + size],
                                "source_range": [offset, offset + size], "partial_interaction": True}
                    if tokens([fragment]) <= cap:
                        best, low = size, size + 1
                    else:
                        high = size - 1
                if not best:
                    raise ValueError("消息元数据超过批次额度")
                pieces.append([{**record, "content": content[offset:offset + best],
                                "source_range": [offset, offset + best], "partial_interaction": True}])
                offset += best
    batches, current = [], []
    for piece in pieces:
        if current and tokens([*current, *piece]) > cap:
            batches.append(current)
            current = []
        current.extend(piece)
    if current:
        batches.append(current)
    return batches
