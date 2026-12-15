/* Copyright 2026 The OpenXLA Authors.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#ifndef XLA_HLO_ANALYSIS_TILING_ANCHOR_TILING_OPTIONS_H_
#define XLA_HLO_ANALYSIS_TILING_ANCHOR_TILING_OPTIONS_H_

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "xla/xla.pb.h"

namespace xla {

// Parsed experimental anchor tiling options from
// `DebugOptions::xla_experimental_anchor_tiling_options`.
struct AnchorTilingOptions {
  // Base toggle for experimental anchor tiling features.
  bool all = false;

  friend bool operator==(const AnchorTilingOptions&,
                         const AnchorTilingOptions&) = default;
};

// Parses a comma-separated `--xla_experimental_anchor_tiling_options` flag
// value (`key` or `key=val`, where a bare `key` is equivalent to `key=true`),
// validates all entries (including overwritten duplicates), and merges them
// into `debug_options.xla_experimental_anchor_tiling_options`. Leaves
// `debug_options` unmodified if any entry is invalid.
absl::Status ApplyAnchorTilingOptionsFlag(absl::string_view flag_value,
                                          DebugOptions& debug_options);

// Parses and validates `xla_experimental_anchor_tiling_options` from
// `debug_options`.
absl::StatusOr<AnchorTilingOptions> ParseAnchorTilingOptions(
    const DebugOptions& debug_options);

}  // namespace xla

#endif  // XLA_HLO_ANALYSIS_TILING_ANCHOR_TILING_OPTIONS_H_
