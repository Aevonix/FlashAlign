# SPDX-FileCopyrightText: 2026 Aevonix Inc and the respective contributors
# SPDX-License-Identifier: AGPL-3.0-only
# Commercial licensing: see COMMERCIAL.md in the FlashAlign repository.
"""Request metadata and a CPU reference for native adaptive/CED row mapping."""
import math


def output_view(output):
    if output.ndim == 2:
        return output
    if output.ndim == 3 and output.shape[2] == 1:
        return output[:, :, 0]
    raise ValueError('Unsupported native projection output layout')


def batch_requests(request_ids, selections, profile_name, profile_digest):
    owners, strengths = [], []
    for request_id in request_ids:
        selection = selections.get(request_id)
        if selection is None:
            owners.append(False)
            strengths.append(0.0)
            continue
        if selection.name != profile_name or selection.digest != profile_digest:
            raise ValueError("Worker profile identity mismatch")
        if not math.isfinite(selection.scale) or not 0 < selection.scale <= 1:
            raise ValueError("Invalid worker profile strength")
        owners.append(True)
        strengths.append(float(selection.scale))
    return owners, strengths
