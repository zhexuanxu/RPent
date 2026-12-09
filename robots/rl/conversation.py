# Copyright 2026 The RPent Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Compatibility re-export of ``robots.rl.protocol.conversation``."""

from robots.rl.protocol.conversation import (  # noqa: F401
    DEFAULT_IMAGE_TOKENS,
    IMAGE_PLACEHOLDER_PREFIX,
    MAX_IMAGE_PIXELS,
    MERGE_SIZE,
    MIN_IMAGE_PIXELS,
    PATCH_SIZE,
    READONLY_MEASUREMENT_TOOLS,
    TOOL_RESPONSE_CLOSE,
    TOOL_RESPONSE_OPEN,
    CompactionConfig,
    EpisodeConversation,
    LogicalMessage,
    _materialize_openai_wire,
    _parse_opening_cameras,
    _strip_message_images,
    _strip_message_thinking,
    assistant_message,
    count_image_tokens,
    count_image_tokens_from_size,
    estimate_logical_tokens,
    file_id_for,
    find_safe_cutoff,
    opening_message,
    retry_message,
    smart_resize_dimensions,
    tool_return_message,
    validate_tool_calls,
    validate_tool_calls_batch,
)
