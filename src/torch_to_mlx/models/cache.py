"""Expose Hugging Face cache updates as explicit graph tensor values."""


class ExportCache:
    """Adapt the cache update interface to tensor inputs and outputs for export."""

    def __init__(self, previous, visible_positions=None):
        self.previous = previous
        self.visible_positions = visible_positions
        self.updated = []

    def update(self, keys, values, layer_idx, cache_kwargs):
        if self.previous:
            # Capture a tensor update so the resulting cache can be returned from the graph.
            position = cache_kwargs["cache_position"]
            keys = self.previous[2 * layer_idx].index_copy(2, position, keys)  # Update the token axis.
            values = self.previous[2 * layer_idx + 1].index_copy(2, position, values)  # Keep matching KV positions.
        # Return full buffers to the runtime, even if attention only reads the prefix.
        self.updated.extend((keys, values))
        if self.visible_positions is not None:
            return (
                keys.index_select(2, self.visible_positions),  # The executor lowers this prefix read to a slice.
                values.index_select(2, self.visible_positions),  # Read the same token range for values.
            )
        return keys, values


