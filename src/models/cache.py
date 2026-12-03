"""Expose Hugging Face cache updates as explicit graph tensor values."""


class ExportCache:
    """Adapt the cache update interface to tensor inputs and outputs for export."""

    def __init__(self, previous, visible_positions=None):
        """Initialize graph-visible key/value cache bookkeeping.

        Inputs:
            self: Instance providing the state and behavior described by this method.
            previous: Flat per-layer key/value tensors; an empty sequence starts a fresh prompt
                cache.
            visible_positions: Optional prefix indices selecting the populated token positions
                used by attention.

        Output:
            None: Stores prior state and starts an empty updated-output list.
        """
        self.previous = previous
        self.visible_positions = visible_positions
        self.updated = []

    def update(self, keys, values, layer_idx, cache_kwargs):
        """Write one layer cache and expose its visible attention inputs.

        Inputs:
            self: Instance providing the state and behavior described by this method.
            keys: New key tensor for this layer.
            values: New value tensor for this layer.
            layer_idx: Zero-based layer index locating its pair in previous.
            cache_kwargs: Model cache options; cache_position supplies write indices when
                previous exists.

        Output:
            keys: Full updated keys, or a selected prefix when visible_positions is supplied.
            values: Full updated values, or the same selected prefix.
            Fresh-cache case: Uses the new keys/values directly without index_copy.

        Side effects:
            self.updated: Appends full key/value buffers even when the returned tensors are
                prefix slices.
        """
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


